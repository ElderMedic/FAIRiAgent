# FAIRiAgent Paper Experiments v1

This directory is the working root for the FAIRiAgent manuscript package. All paper-facing artifacts should be organized here: analysis outputs, figure/table assets, manuscript drafts, and process records.

## Directory Layout

See **`ASSETS.md`** for the full asset map and regeneration commands.

- `analysis/`: machine-readable metrics exports generated from evaluation runs.
- `figures/`: manuscript figures (`fig3`, `fig4`, `supp_fig1`) in `.png` and `.pdf`.
- `figures/presentation/`: seminar / slide experiment panels (`exp1`–`exp3`, poster combined).
- `tables/`: manuscript tables in `.csv` and future export-ready formats.
- `manuscript/`: assembled paper draft and report text.
- `records/`: provenance, run inventories, implementation status, and asset manifests.
- `logs/`: future experiment logs and execution transcripts for manuscript runs.
- `run_paper_analysis.py`: analysis entrypoint for the current preliminary dataset bundle.
- `generate_figures.py`: figure generator for the current preliminary dataset bundle.
- `results/`: validated intermediate result summaries derived from real run artifacts.

Only the scripts and these two Markdown files are tracked; git ignores the asset folders listed above.

## Canonical Inputs

The current `v1` bundle is built from:

- `evaluation/datasets/annotated/values/ground_truth_*_values.json`
- `evaluation/runs/docinputs/`
- `evaluation/runs/compare_20260503/`
- `evaluation/runs/loop_v1/`
- `evaluation/runs/loop_v2/`

CompBioBench runs under `evaluation/runs/compbiobench/` are recorded in the manifest but are not the primary source for the current manuscript figures.

## Model Policy

For manuscript execution in this workspace, the following **5 local Ollama models** are required:

| # | Model | Ollama tag | Type | Config |
|---|-------|-----------|------|--------|
| M1 | Qwen 3.5 9B | `qwen3.5:9b` | 9B dense | `ollama_qwen3.5-9b_v1.4.0.env` |
| M2 | Qwen 3.6 27B | `qwen3.6:27b` | 27B dense | `ollama_qwen3.6-27b_v1.4.0.env` |
| M3 | Qwen 3.6 35B | `qwen3.6:35b` | 35B A3B MoE | `ollama_qwen3.6-35b_v1.4.0.env` |
| M4 | Gemma 4 31B | `gemma4:31b` | 31B dense | `ollama_gemma4-31b_v1.4.0.env` |
| M5 | GPT-OSS 20B | `gpt-oss:20b` | MoE (21B total, 3.6B active) | `ollama_gpt-oss-20b_v1.5.0.env` |

Configs at `evaluation/config/model_configs/`. Batch runner: `evaluation/scripts/run_batch_evaluation.py --model-configs <configs...>`.

Any new paper-facing output should be added here rather than scattered across `docs/`, `output/`, or ad hoc evaluation subdirectories.