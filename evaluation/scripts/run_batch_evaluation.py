#!/usr/bin/env python3
"""
Batch Evaluation Runner for FAIRiAgent

Runs FAIRiAgent on multiple documents with different model configurations.
All runs are tracked in LangSmith with appropriate metadata.
"""

import sys
import argparse
import json
import asyncio
from pathlib import Path
from typing import Dict, List, Any
from datetime import datetime
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add parent directory to path to import FAIRiAgent
sys.path.insert(0, str(Path(__file__).parents[2]))

try:
    import dotenv
    from dotenv import load_dotenv
except ImportError:
    class _FallbackDotenv:
        @staticmethod
        def load_dotenv(path=None, override=False):
            if path is None:
                return False
            env_path = Path(path)
            if not env_path.exists():
                return False
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                if override or key not in os.environ:
                    os.environ[key] = value
            return True

    dotenv = _FallbackDotenv()
    load_dotenv = dotenv.load_dotenv

# Patch dotenv to prevent crashes from malformed .env files in root
# This is necessary because fairifier/config.py loads .env on import
original_load_dotenv = dotenv.load_dotenv

def safe_load_dotenv(*args, **kwargs):
    try:
        return original_load_dotenv(*args, **kwargs)
    except Exception as e:
        print(f"⚠️ Warning: load_dotenv failed (ignoring): {e}")
        return False

dotenv.load_dotenv = safe_load_dotenv

from fairifier.output_paths import (
    FAIRDS_METADATA_EXCEL_FILENAME,
    LEGACY_METADATA_OUTPUT_FILENAME,
    METADATA_OUTPUT_FILENAME,
    resolve_metadata_output_read_path,
)


AUTO_RESUME_REQUIRED_ARTIFACTS = (
    "workflow_report.json",
    "runtime_config.json",
    "auto_repair_trace.json",
    "isa_values_json.json",
    FAIRDS_METADATA_EXCEL_FILENAME,
)


def _is_auto_retrieval_mode() -> bool:
    return str(os.getenv("FAIRIFIER_RETRIEVAL_MODE") or "").strip().lower() == "auto"


def missing_resume_artifacts(run_dir: Path, *, auto_mode: bool) -> List[str]:
    """Return artifacts that must exist before reusing a prior successful run."""
    missing: List[str] = []
    if resolve_metadata_output_read_path(run_dir) is None:
        missing.append(METADATA_OUTPUT_FILENAME)
    if auto_mode:
        missing.extend(
            name for name in AUTO_RESUME_REQUIRED_ARTIFACTS
            if not (run_dir / name).exists()
        )
    return missing


class BatchEvaluationRunner:
    """Run FAIRiAgent on multiple documents with different configurations."""
    
    def __init__(
        self,
        ground_truth_path: Path,
        model_configs: List[Path],
        output_dir: Path,
        env_file: Path,
        exclude_documents: List[str] = None,
        include_documents: List[str] = None,
        timeout: int = 3600
    ):
        """
        Initialize batch runner.

        Args:
            ground_truth_path: Path to ground truth JSON
            model_configs: List of model config .env files
            output_dir: Output directory for all runs
            env_file: Main evaluation env file
            exclude_documents: List of document IDs to exclude (default: None)
            timeout: Timeout per document run in seconds (default: 3600)
        """
        self.ground_truth_path = ground_truth_path
        self.model_configs = model_configs
        self.output_dir = output_dir
        self.env_file = env_file
        self.timeout = timeout
        self.include_documents = include_documents or []
        
        # Load ground truth
        with open(ground_truth_path, 'r', encoding='utf-8') as f:
            gt_data = json.load(f)
            all_documents = gt_data.get('documents', [])
        
        if self.include_documents:
            include_set = set(self.include_documents)
            self.documents = [
                doc for doc in all_documents
                if doc.get('document_id') in include_set
            ]
            print(f"✅ Including documents: {', '.join(sorted(include_set))}")
        elif exclude_documents:
            self.documents = [
                doc for doc in all_documents 
                if doc.get('document_id') not in exclude_documents
            ]
            excluded = [doc.get('document_id') for doc in all_documents if doc.get('document_id') in exclude_documents]
            if excluded:
                print(f"🚫 Excluding documents: {', '.join(excluded)}")
        else:
            self.documents = all_documents
        
        print(f"📊 Loaded {len(self.documents)} documents from ground truth")
        print(f"🔧 Testing {len(model_configs)} model configurations")
    
    async def run_all(self, repeats: int = 1, max_workers: int = 1):
        """
        Run all evaluations.
        
        Args:
            repeats: Number of times to repeat each document evaluation
            max_workers: Maximum number of parallel runs (default: 1, sequential)
        """
        results = {
            'run_metadata': {
                'start_time': datetime.now().isoformat(),
                'ground_truth_path': str(self.ground_truth_path),
                'n_documents': len(self.documents),
                'n_model_configs': len(self.model_configs),
                'model_configs': [str(c) for c in self.model_configs],
                'repeats': repeats
            },
            'per_model_per_document': {}
        }
        
        # Run each model config
        for config_path in self.model_configs:
            config_name = config_path.stem  # e.g., "anthropic" from "anthropic.env"
            print(f"\n{'='*70}")
            print(f"🚀 Running with config: {config_name} (Repeats: {repeats})")
            print(f"{'='*70}\n")
            
            model_results = await self._run_with_config(config_path, config_name, repeats, max_workers)
            results['per_model_per_document'][config_name] = model_results
        
        results['run_metadata']['end_time'] = datetime.now().isoformat()
        
        # Save run metadata
        metadata_file = self.output_dir / 'run_metadata.json'
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✅ Batch evaluation complete!")
        print(f"📄 Run metadata saved to: {metadata_file}")
        
        self._prepare_outputs_layout()
        
        # Run evaluators to compute detailed metrics
        print(f"\n📊 Running evaluators to compute detailed metrics...")
        try:
            eval_results = self._run_evaluators()
            if eval_results:
                eval_file = self.output_dir / 'evaluation_results.json'
                with open(eval_file, 'w', encoding='utf-8') as f:
                    json.dump(eval_results, f, indent=2)
                print(f"✅ Evaluation results saved to: {eval_file}")
        except Exception as e:
            print(f"⚠️  Failed to run evaluators: {e}")
            print(f"   You can manually run: python evaluation/scripts/evaluate_outputs.py --run-dir {self.output_dir} --ground-truth {self.ground_truth_path} --env-file {self.env_file}")
        
        return results
    
    def _run_evaluators(self) -> Dict[str, Any]:
        """
        Run evaluators on batch outputs to compute detailed metrics.
        
        Returns:
            Evaluation results dict
        """
        try:
            # Import evaluator orchestrator
            eval_script_path = Path(__file__).parent / 'evaluate_outputs.py'
            if not eval_script_path.exists():
                print(f"⚠️  Evaluation script not found: {eval_script_path}")
                return None
            
            # Run evaluation script as subprocess to avoid import conflicts
            python_exe = sys.executable
            cmd = [
                python_exe,
                str(eval_script_path),
                '--run-dir', str(self.output_dir),
                '--ground-truth', str(self.ground_truth_path),
                '--env-file', str(self.env_file)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600,
                check=False
            )
            
            if result.returncode == 0:
                # Try to load evaluation results
                eval_file = self.output_dir / 'evaluation_results.json'
                if eval_file.exists():
                    with open(eval_file, 'r', encoding='utf-8') as f:
                        return json.load(f)
                return {'status': 'completed', 'output': result.stdout}
            else:
                print(f"⚠️  Evaluator script returned code {result.returncode}")
                if result.stderr:
                    print(f"   Error: {result.stderr[:500]}")
                return None
                
        except Exception as e:
            print(f"⚠️  Error running evaluators: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def _prepare_outputs_layout(self) -> None:
        """Create outputs/{config_name} symlinks expected by evaluate_outputs.py."""
        outputs_dir = self.output_dir / 'outputs'
        outputs_dir.mkdir(parents=True, exist_ok=True)
        for config_path in self.model_configs:
            config_name = config_path.stem
            src = self.output_dir / config_name
            dst = outputs_dir / config_name
            if not src.exists():
                continue
            if dst.exists() or dst.is_symlink():
                continue
            dst.symlink_to(src.resolve(), target_is_directory=True)
    
    async def _run_with_config(
        self,
        config_path: Path,
        config_name: str,
        repeats: int = 1,
        max_workers: int = 1
    ) -> Dict[str, Any]:
        """
        Run all documents with a specific model config.
        
        Args:
            config_path: Path to model config .env file
            config_name: Name identifier for this config
            repeats: Number of repetitions
            max_workers: Maximum number of parallel runs (default: 1, sequential)
            
        Returns:
            Dict mapping document_id -> list of results (one per repeat)
        """
        # Load env files for os.environ (printed below and inherited by subprocess).
        # Model config first (LLM provider/model), then evaluation env overrides
        # rollout flags such as FAIRIFIER_RETRIEVAL_SHADOW_MODE and tuned budgets.
        load_dotenv(config_path, override=True)
        load_dotenv(self.env_file, override=True)
        
        provider = os.getenv('LLM_PROVIDER', 'unknown')
        model = os.getenv('FAIRIFIER_LLM_MODEL', 'unknown')
        
        print(f"📊 Config: {config_name}")
        print(f"🤖 Model: {provider}/{model}")
        print(f"⚡ Parallel workers: {max_workers}\n")
        
        # Create output directory for this config
        config_output_dir = self.output_dir / config_name
        config_output_dir.mkdir(parents=True, exist_ok=True)
        
        model_results = {}
        
        # Run each document
        for doc_idx, doc in enumerate(self.documents, 1):
            doc_id = doc['document_id']
            doc_path = doc['document_path']
            
            print(f"[{doc_idx}/{len(self.documents)}] Processing: {doc_id}")
            
            # Prepare all run tasks
            run_tasks = [
                (doc_id, doc_path, config_name, config_path, config_output_dir, run_idx)
                for run_idx in range(1, repeats + 1)
            ]
            
            # Run in parallel if max_workers > 1
            if max_workers > 1 and len(run_tasks) > 1:
                print(f"   Running {len(run_tasks)} runs in parallel (max {max_workers} workers)...")
                doc_results = self._run_parallel(run_tasks, max_workers)
            else:
                # Sequential execution
                doc_results = []
                for task in run_tasks:
                    doc_id, doc_path, config_name, config_path, config_output_dir, run_idx = task
                    print(f"   Running repeat {run_idx}/{repeats}...")
                    
                    try:
                        result = self._run_single_document(
                            doc_id=doc_id,
                            doc_path=doc_path,
                            config_name=config_name,
                            config_path=config_path,
                            config_output_dir=config_output_dir,
                            run_idx=run_idx,
                            timeout=self.timeout
                        )
                        doc_results.append(result)
                        
                        status = "✅ SUCCESS" if result['success'] else "❌ FAILED"
                        print(f"   Run {run_idx}: {status}")

                    except Exception as e:
                        print(f"   Run {run_idx}: ❌ ERROR: {e}")
                        doc_results.append({
                            'success': False,
                            'error': str(e),
                            'document_id': doc_id,
                            'config_name': config_name,
                            'run_idx': run_idx
                        })
                        
                        # If it's a JSON parsing error, stop remaining runs
                        if 'JSON' in str(e) and 'parse' in str(e).lower():
                            print(f"   ⛔ JSON parsing error detected - stopping all remaining runs for {doc_id}")
                            for remaining_idx in range(run_idx + 1, repeats + 1):
                                doc_results.append({
                                    'success': False,
                                    'error': 'Skipped due to JSON parsing error in previous run',
                                    'document_id': doc_id,
                                    'config_name': config_name,
                                    'run_idx': remaining_idx
                                })
                            break
            
            # Sort results by run_idx to maintain order
            doc_results.sort(key=lambda x: x.get('run_idx', 0))
            model_results[doc_id] = doc_results
        
        return model_results
    
    def _run_parallel(self, run_tasks: List[tuple], max_workers: int) -> List[Dict[str, Any]]:
        """
        Run multiple document runs in parallel.
        
        Args:
            run_tasks: List of (doc_id, doc_path, config_name, config_path, config_output_dir, run_idx) tuples
            max_workers: Maximum number of parallel workers
            
        Returns:
            List of result dictionaries
        """
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_task = {
                executor.submit(
                    self._run_single_document,
                    doc_id=task[0],
                    doc_path=task[1],
                    config_name=task[2],
                    config_path=task[3],
                    config_output_dir=task[4],
                    run_idx=task[5],
                    timeout=self.timeout
                ): task
                for task in run_tasks
            }
            
            # Collect results as they complete
            completed_results = {}
            for future in as_completed(future_to_task):
                task = future_to_task[future]
                run_idx = task[5]
                
                try:
                    result = future.result()
                    completed_results[run_idx] = result
                    
                    status = "✅ SUCCESS" if result['success'] else "❌ FAILED"
                    print(f"   Run {run_idx}: {status}")

                except Exception as e:
                    print(f"   Run {run_idx}: ❌ ERROR: {e}")
                    completed_results[run_idx] = {
                        'success': False,
                        'error': str(e),
                        'document_id': task[0],
                        'config_name': task[2],
                        'run_idx': run_idx
                    }

        # Sort by run_idx
        for run_idx in sorted(completed_results.keys()):
            results.append(completed_results[run_idx])
        
        return results
    
    def _run_single_document(
        self,
        doc_id: str,
        doc_path: str,
        config_name: str,
        config_path: Path,
        config_output_dir: Path,
        run_idx: int = 1,
        timeout: int = 3600
    ) -> Dict[str, Any]:
        """
        Run FAIRiAgent on a single document using CLI (same as manual execution).

        Args:
            timeout: Per-document timeout in seconds (default: 3600)

        Returns:
            Result dict with success status and file paths
        """
        # Create document-specific output directory for this run
        doc_output_dir = config_output_dir / doc_id / f"run_{run_idx}"
        doc_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Skip if already completed successfully
        eval_result_file = doc_output_dir / 'eval_result.json'
        if eval_result_file.exists():
            try:
                with open(eval_result_file, 'r', encoding='utf-8') as f:
                    eval_data = json.load(f)
                if eval_data.get('success', False):
                    missing_artifacts = missing_resume_artifacts(
                        doc_output_dir,
                        auto_mode=_is_auto_retrieval_mode(),
                    )
                    if not missing_artifacts:
                        print(f"   Run {run_idx}: Already completed successfully (skipping execution)")
                        return eval_data
                    print(
                        "   Run "
                        f"{run_idx}: Previous success missing required artifacts "
                        f"({', '.join(missing_artifacts)}); rerunning"
                    )
            except Exception as e:
                pass
        
        # Resolve document path (might be relative to evaluation dir)
        project_root = Path(__file__).parents[2]
        if not Path(doc_path).is_absolute():
            # Try relative to project root
            resolved_doc_path = project_root / doc_path
            if not resolved_doc_path.exists():
                # Try relative to evaluation dir
                resolved_doc_path = Path(__file__).parents[1] / doc_path
        else:
            resolved_doc_path = Path(doc_path)
        
        if not resolved_doc_path.exists():
            raise FileNotFoundError(f"Document not found: {doc_path}")
        
        # Unique project_id used for both the CLI run and eval_result.json
        pid = f"eval_{config_name}_{doc_id}_run{run_idx}"
        
        # Run FAIRiAgent CLI exactly like manual execution
        # This ensures all configuration loading happens the same way
        start_time = datetime.now()
        
        # Build command: python -m fairifier.cli process <doc> --output-dir <out> --env-file <config>
        python_exe = sys.executable
        cmd = [
            python_exe,
            '-m', 'fairifier.cli',
            'process',
            str(resolved_doc_path),
            '--output-dir', str(doc_output_dir),
            '--env-file', str(config_path),
            '--project-id', pid
        ]
        
        # Run CLI command with full environment (preserve PATH and other env vars)
        # This ensures MinerU and other tools are accessible
        env = os.environ.copy()
        
        # Run CLI command
        try:
            result = subprocess.run(
                cmd,
                cwd=str(project_root),
                env=env,  # Pass full environment
                capture_output=True,
                text=True,
                timeout=timeout,  # configurable timeout
                check=False  # Don't raise on non-zero exit
            )
            
            end_time = datetime.now()
            runtime = (end_time - start_time).total_seconds()
            
            # Save CLI output for debugging
            cli_output_path = doc_output_dir / 'cli_output.txt'
            with open(cli_output_path, 'w', encoding='utf-8') as f:
                f.write(f"Command: {' '.join(cmd)}\n")
                f.write(f"Return code: {result.returncode}\n")
                f.write(f"\n=== STDOUT ===\n{result.stdout}\n")
                f.write(f"\n=== STDERR ===\n{result.stderr}\n")
            
            success = result.returncode == 0

            # Check if metadata.json was created (or legacy metadata_json.json)
            metadata_json_path = resolve_metadata_output_read_path(doc_output_dir)
            if metadata_json_path is None:
                found_metadata = []
                for _name in (METADATA_OUTPUT_FILENAME, LEGACY_METADATA_OUTPUT_FILENAME):
                    found_metadata.extend(doc_output_dir.rglob(_name))
                if found_metadata:
                    metadata_json_path = found_metadata[0]

            if metadata_json_path is None or not metadata_json_path.exists():
                success = False
                error_msg = (
                    f"{METADATA_OUTPUT_FILENAME} (or legacy "
                    f"{LEGACY_METADATA_OUTPUT_FILENAME}) not found after workflow completion"
                )
            else:
                error_msg = None

            if not success and error_msg:
                print(f"   ⚠️  CLI returned code {result.returncode}: {error_msg}")
                if result.stderr:
                    print(f"   Error: {result.stderr[:200]}")
            
        except subprocess.TimeoutExpired:
            end_time = datetime.now()
            runtime = (end_time - start_time).total_seconds()
            success = False
            error_msg = f"Workflow timed out after {runtime:.1f} seconds"
            metadata_json_path = None
            cli_output_path = doc_output_dir / 'cli_output.txt'
            with open(cli_output_path, 'w', encoding='utf-8') as f:
                f.write(f"Command: {' '.join(cmd)}\n")
                f.write(f"Error: {error_msg}\n")
        
        # Extract metadata from JSON if available
        metadata_fields = []
        n_fields_extracted = 0
        confidence_scores = {}
        if metadata_json_path and metadata_json_path.exists():
            try:
                with open(metadata_json_path, 'r', encoding='utf-8') as f:
                    metadata_json = json.load(f)
                # Count actual FAIR-DS metadata fields from isa_structure
                if isinstance(metadata_json, dict):
                    isa = metadata_json.get('isa_structure', {})
                    for sheet, content in isa.items():
                        if isinstance(content, dict) and 'fields' in content:
                            fields = content['fields']
                            if isinstance(fields, list):
                                metadata_fields.extend(fields)
                    # Also count inferred metadata extensions
                    extensions = metadata_json.get('inferred_metadata_extensions', {})
                    if isinstance(extensions, list):
                        metadata_fields.extend(extensions)
                    elif isinstance(extensions, dict):
                        for ext_fields in extensions.values():
                            if isinstance(ext_fields, list):
                                metadata_fields.extend(ext_fields)
                    n_fields_extracted = len(metadata_fields)
                    # Extract confidence scores
                    confidence_scores = metadata_json.get('confidence_scores', {})
            except Exception as e:
                print(f"   ⚠️  Could not parse metadata_json: {e}")
        
        result = {
            'success': success,
            'project_id': pid,
            'document_id': doc_id,
            'config_name': config_name,
            'run_idx': run_idx,
            'runtime_seconds': runtime,
            'start_time': start_time.isoformat(),
            'end_time': end_time.isoformat(),
            'output_dir': str(doc_output_dir),
            'metadata_json_path': str(metadata_json_path) if metadata_json_path else None,
            'n_fields_extracted': n_fields_extracted,
            'confidence_scores': confidence_scores,
            'error': error_msg
        }
        
        # Save individual result
        result_file = doc_output_dir / 'eval_result.json'
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        
        return result


async def main():
    parser = argparse.ArgumentParser(
        description="Batch Evaluation Runner for FAIRiAgent",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--env-file', type=Path, required=True,
                       help='Main evaluation env file')
    parser.add_argument('--model-configs', type=Path, nargs='+', required=True,
                       help='Model config .env files')
    parser.add_argument('--ground-truth', type=Path, required=True,
                       help='Ground truth JSON file')
    parser.add_argument('--output-dir', type=Path, required=True,
                       help='Output directory for all runs')
    parser.add_argument('--repeats', type=int, default=1,
                       help='Number of repeats per document (default: 1)')
    parser.add_argument('--workers', type=int, default=1,
                       help='Number of parallel workers for running multiple repeats (default: 1, sequential)')
    parser.add_argument('--timeout', type=int, default=3600,
                       help='Timeout per document run in seconds (default: 3600). Increase for slower models (e.g., --timeout 7200 for Ollama).')
    parser.add_argument('--exclude-documents', type=str, nargs='+', default=None,
                       help='Document IDs to exclude from evaluation (e.g., --exclude-documents dataset_d)')
    parser.add_argument('--include-documents', type=str, nargs='+', default=None,
                       help='Document IDs to include (overrides --exclude-documents)')
    parser.add_argument('--approval-id', type=str, default=None,
                       help='Researcher approval identifier required before model calls')
    
    args = parser.parse_args()

    if not args.approval_id:
        parser.error(
            'model execution requires --approval-id after the token/cost estimate has been reviewed; '
            'use the v2 manifest runner for new benchmark results'
        )
    
    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize runner
    runner = BatchEvaluationRunner(
        ground_truth_path=args.ground_truth,
        model_configs=args.model_configs,
        output_dir=args.output_dir,
        env_file=args.env_file,
        exclude_documents=args.exclude_documents,
        include_documents=args.include_documents,
        timeout=args.timeout
    )
    
    # Run all evaluations
    await runner.run_all(repeats=args.repeats, max_workers=args.workers)
    
    return 0


if __name__ == '__main__':
    sys.exit(asyncio.run(main()))
