# Evaluation Analysis Framework

Comprehensive, reusable analysis framework for FAIRiAgent evaluation results.
Contract and commands: [evaluation/README.md](../README.md). Catalog: [docs/INDEX.md](../../docs/INDEX.md).

## Current Status

This folder contains both:

- `legacy benchmark analysis` for the earlier multi-model comparison (`qwen_max`, `gpt-5.1`, `sonnet`, local Ollama models) — **historical only**
- a walkthrough for reading one run folder (below)

Do not mix historical `qwen_max` success-rate narratives with later benchmark v2 campaigns.

## Quick Start For Non-Computational Users

If a user wants to understand "what happened in one run?" do **not** start from the full analysis code.
Start from one concrete run folder (any folder the CLI or `evaluation/scripts/run_batch_evaluation.py` wrote; `evaluation/runs/` is ignored by git, so pick one of your own).

A run folder contains `deliverables/`, `logs/`, `reports/` and `workspace/`. Runs written before 2.3.0 keep the files flat in the run folder, and the oldest name the metadata file `metadata_json.json`.

### Read the result in 3 steps

```mermaid
flowchart LR
    A[reports/workflow_report.json] --> B[deliverables/metadata.json]
    B --> C[evaluation_results.json or run comparison]
```

1. `reports/workflow_report.json`

- Read this first to answer:
  - Did the workflow finish?
  - How many fields were extracted?
  - Which metadata packages were used?
  - Does the result need human review?

2. `deliverables/metadata.json`

- Read this second to answer:
  - What metadata was actually generated?
  - Which values are `confirmed` vs `provisional`?
  - Which ISA levels are populated: `investigation`, `study`, `assay`, `sample`, `observationunit`?

3. `evaluation_results.json`

- Read this last when you want comparison:
  - How complete is this result against ground truth?
  - How much of the required metadata is covered?
  - Is the result structurally valid?
  - Is the updated workflow better than earlier runs?

## Example Tutorial: How To Explain One Result

### Step 1. Explain the input

Say what kind of document went in (a peer-reviewed paper, a project proposal, a report) and whether it came with supplementary tables. Documents that mix project administration, organism information and multi-site experimental planning are harder than a standard paper.

### Step 2. Explain what the workflow does

Use this plain-language summary:

```text
Document in
→ identify document type and important study context
→ choose relevant metadata packages
→ plan the studies, samples, materials and results the paper reports (reviewed)
→ fill each record's values from the text and tables
→ generate structured metadata
→ review confidence and completeness
```

### Step 3. Show the first result summary

In `reports/workflow_report.json`, focus on only these fields:

- `workflow_status`
- `overall_confidence`
- `metadata_overall_confidence`
- `packages_used`
- `total_fields`
- `confirmed_fields`
- `provisional_fields`

For non-computational users, interpret them as:

- `workflow_status`: whether the run finished normally
- `overall_confidence`: overall trust in the run
- `metadata_overall_confidence`: trust in the extracted metadata values
- `packages_used`: which metadata templates/checklists were chosen
- `confirmed/provisional`: which values are likely strong vs still need human checking

### Step 4. Show the metadata itself

Then open `deliverables/metadata.json` and inspect its `isa_structure` block in this order:

1. `investigation`
2. `study`
3. `assay`
4. `sample`
5. `observationunit`

This is the easiest way for non-computational users to understand the result because it follows a research logic:

- project
- study
- measurement
- sample
- unit/site/context

### Step 5. Explain why evaluation matters

Use `evaluation_results.json` only after showing the result itself. `evaluation/scripts/evaluate_outputs.py` writes it to `<run-dir>/results/evaluation_results.json`.

The most useful metrics for non-technical explanation are:

- `required_completeness`: how much of the must-have metadata was captured
- `overall_completeness`: how much of all expected metadata was captured
- `schema_compliance_rate`: whether the output structure is valid
- `overall_score`: overall quality judgment

### Step 6. Use before/after comparison

For a simple tutorial narrative, compare the `results/evaluation_results.json` of two runs on the same documents, one from an older workflow version and one from a newer one, and point to the change in:

- aggregate score
- completeness
- required-field coverage
- schema compliance

That comparison is a single-run tutorial only and is not a benchmark v2 headline.

## Recommended Reading Paths

### For a user who wants to understand one result

1. `<run-dir>/reports/workflow_report.json`
2. `<run-dir>/deliverables/metadata.json`
3. `<run-dir>/results/evaluation_results.json`

## Architecture

The analysis framework is designed to be:
- **Generic**: Automatically discovers models and documents
- **Extensible**: Easy to add new metrics and visualizations
- **Maintainable**: Clear separation of concerns

### Directory Structure

```
evaluation/analysis/
├── __init__.py
├── config.py                    # Configuration (exclusions, mappings)
├── baseline_comparison.py        # Baseline data loading and processing
├── run_analysis.py              # Main entry point
├── data_loaders/
│   └── evaluation_loader.py    # Discovers and loads evaluation results
├── analyzers/
│   ├── model_performance.py     # Model performance metrics
│   ├── workflow_reliability.py  # Workflow reliability analysis
│   ├── failure_patterns.py      # Failure pattern analysis
│   └── pass_at_k.py             # Pass@k metrics (SWE-agent style)
├── visualizations/
│   ├── model_comparison.py      # Model comparison charts
│   ├── workflow_reliability.py  # Reliability visualizations
│   ├── failure_analysis.py      # Failure analysis charts
│   └── baseline_comparison.py   # Baseline vs agentic comparisons
└── reports/
    └── report_generator.py      # Orchestrates all analysis
```

## Usage

### Basic Usage

```bash
# Run full analysis
python evaluation/analysis/run_analysis.py

# Custom output directory
python evaluation/analysis/run_analysis.py --output-dir results/

# Filter specific runs
python evaluation/analysis/run_analysis.py --pattern "qwen_*"
```

### Configuration

Edit `evaluation/analysis/config.py` to:
- Exclude specific models or documents
- Map model name variants to canonical names
- Configure display names and colors
- Normalize document IDs

### Adding New Models

The framework automatically discovers new models. Just:
1. Add new runs to `evaluation/runs/`
2. Run analysis - new models will be included automatically
3. Optionally add display name/color in `config.py`

### Adding New Documents

Similarly, new documents are auto-discovered:
1. Add new document runs
2. Run analysis - new documents will be included
3. Optionally normalize document IDs in `config.py` if needed

## Output Structure

```
evaluation/analysis/output/
├── figures/                      # All visualization PNG files
├── tables/                       # CSV and LaTeX tables
│   ├── model_rankings.csv/tex
│   ├── reliability_summary.csv/tex
│   ├── agent_reliability.csv/tex
│   ├── failure_by_agent.csv/tex
│   ├── pass_at_k_lenient.csv/tex   # Pass@k with lenient criteria
│   ├── pass_at_k_moderate.csv/tex  # Pass@k with moderate criteria
│   ├── pass_at_k_strict.csv/tex    # Pass@k with strict criteria
│   ├── pass_at_k_by_document.csv   # Pass@k breakdown by document
│   └── pass_at_k_multi_criteria.csv # Comparison across criteria
├── data/                         # Processed data (CSV)
│   ├── model_performance.csv
│   ├── document_performance.csv
│   ├── workflow_reliability.csv
│   └── pass_at_k_report.json       # Full pass@k analysis report
└── analysis_summary.json         # Summary statistics
```

## Key Features

### Automatic Discovery
- Discovers all models from run directories
- Discovers all documents from evaluation results
- Merges runs from same model (handles reruns automatically)

### Baseline Comparison
- Automatically detects baseline runs (directories starting with `baseline_`)
- Compares baseline vs agentic workflows
- Generates per-document and overall comparisons

### Pass@k Analysis
- Similar to SWE-agent benchmark metrics
- Calculates probability of success in k attempts
- Configurable success criteria with presets:
  - `basic`: Any output
  - `lenient`: Minimal quality
  - `moderate`: Recommended default
  - `strict`: High quality
  - `very_strict`: Publication-ready
- Generates tables: `pass_at_k_*.csv`, `pass_at_k_*.tex`
- Multi-criteria comparison across presets

### Model Name Normalization
- Merges variant names (e.g., `gpt5` + `openai_gpt5` → `GPT-5`)
- Configurable via `MODEL_MERGE_MAP` in `config.py`

### Document ID Normalization
- Handles different document IDs between baseline and agentic
- Configurable via `DOC_ID_MAP` in `config.py`

## Extending the Framework

### Adding New Metrics

1. Add metric calculation to appropriate analyzer in `analyzers/`
2. Update `ReportGenerator` to include new metric
3. Add visualization if needed in `visualizations/`

### Adding New Visualizations

1. Create new visualization class in `visualizations/`
2. Add to `ReportGenerator._generate_*_visualizations()`
3. Export from `visualizations/__init__.py`

## Configuration Reference

### Exclusion Lists

```python
EXCLUDED_MODELS = ['opus', 'anthropic_opus']  # Models to skip
EXCLUDED_DOCUMENTS = ['dataset_d']  # Documents to skip
EXCLUDED_DIRECTORIES = ['archive']  # Directories to skip
```

### Model Configuration

```python
MODEL_MERGE_MAP = {
    'openai_gpt5': 'gpt5',  # Merge variants
    'anthropic_sonnet': 'sonnet',
}

MODEL_DISPLAY_NAMES = {
    'gpt5': 'GPT-5',  # Human-readable names
}

MODEL_COLORS = {
    'gpt5': '#27ae60',  # Visualization colors
}
```

### Document Configuration

```python
DOC_ID_MAP = {
    'aec8570': 'biosensor',  # Normalize document IDs
}
```

## Notes

- The framework automatically handles reruns by merging data from same model
- Baseline runs are detected by directory name prefix (`baseline_*`)
- All exclusions and mappings are configurable in `config.py`
- The framework is designed to work with any number of models/documents
