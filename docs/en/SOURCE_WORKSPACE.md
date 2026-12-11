# Source Workspace and Multi-file Inputs

FAIRiAgent preserves input files in a source workspace instead of treating context
limits as permission to discard information. Prompts receive compact inventories
and evidence snippets; the original source text and table rows remain available in
the run output directory.

## Artifacts

When `FAIRIFIER_SOURCE_WORKSPACE_ENABLED=true`, each run writes under
`workspace/source_workspace/`:

- `workspace/source_workspace/source_manifest.json`: source ids, paths, methods, roles, sizes, and table references.
- `workspace/source_workspace/source_workspace.md`: compact inventory for agents and reports.
- `workspace/source_workspace/sources/source_*.md`: full source text or MinerU markdown;
  created only when at least one source is materialized.
- `workspace/source_workspace/tables/*.jsonl`: full table rows for CSV/TSV/Excel inputs
  and for tables parsed from PDF (MinerU), Markdown and HTML sources, with cells
  labelled by their column headers; the `tables/` directory is not created when
  no tabular rows are available.

For tables parsed from documents, each table reference in `source_manifest.json`
also keeps the table context: captions, footnotes, header status, cell origins
and provenance. Table search returns a compact form of this context with each match.

Single-file runs use the same structure with one source. Directory and zip inputs
create one source per supported file.

## Supplementary Auto-Discovery

When a single manuscript path is provided, FAIRiAgent can scan the parent
directory for adjacent supported supplements (for example Excel/CSV tables next
to a Markdown or PDF paper) and register them in the source workspace. The
earthworm multi-source example under `examples/quickstart/` exercises this path
without requiring a live MinerU conversion.

## Multi-file Stability

Before applying the input-file cap, FAIRiAgent prioritizes likely research files:
main manuscripts, supplements, metadata/sample files, tables, and protocol/method
files. Generic notes or administrative files are downweighted so they are less
likely to consume the limited input budget.

A tabular source whose header names a record identifier plus attribute columns
is classified as a `metadata_table`, whatever its file name. A bundle without a
main manuscript still runs, but the run records a warning, because the
bibliographic identity, study design and sample vocabulary normally come from
the manuscript.

The current merge path still records field conflicts after per-source parsing.
The source workspace is the base for stricter field-level source weighting and
outlier handling in later extraction passes.

## Metadata Evidence Search

During JSON metadata generation, FAIRiAgent builds field-specific evidence
context from the preserved workspace. For each FAIR-DS field, it searches source
text with literal queries from the field name and description. For table inputs,
it searches the full JSONL table rows by column name and cell value, so values
outside the table preview can still be surfaced to the LLM. When the locked
entity plan names metadata-table sources, that table search stays on those
source ids.

When evidence is found, prompts ask the model to cite source references such as
`source_001:123-145` or `source_002 table samples row 4` in the generated
metadata evidence field.

After generation, high-confidence metadata fields are checked for these source
references. If a field is above `FAIRIFIER_METADATA_SOURCE_REF_MIN_CONFIDENCE`
but lacks a source reference, FAIRiAgent downgrades it to
`FAIRIFIER_METADATA_SOURCE_REF_DOWNGRADE_CONFIDENCE` and keeps it provisional.

## Configuration

Use `.env` or shell variables:

```bash
FAIRIFIER_SOURCE_WORKSPACE_ENABLED=true
FAIRIFIER_SOURCE_WORKSPACE_DIR_NAME=source_workspace
FAIRIFIER_SOURCE_MAX_SELECTED_INPUTS=8
FAIRIFIER_SOURCE_INVENTORY_MAX_CHARS_PER_SOURCE=4000
FAIRIFIER_SOURCE_READ_MAX_CHARS=8000
FAIRIFIER_SOURCE_GREP_CONTEXT_CHARS=600
FAIRIFIER_SOURCE_MAX_SEARCH_RESULTS=20
FAIRIFIER_SOURCE_ROLE_DETECTION_ENABLED=true
FAIRIFIER_SOURCE_MIN_RELEVANCE_SCORE=0.35
FAIRIFIER_SOURCE_OUTLIER_POLICY=downweight
FAIRIFIER_METADATA_CONTEXT_MODE=agentic_search
FAIRIFIER_METADATA_MAX_CONTEXT_CHARS_PER_FIELD=12000
FAIRIFIER_METADATA_SOURCE_REF_MIN_CONFIDENCE=0.75
FAIRIFIER_METADATA_SOURCE_REF_DOWNGRADE_CONFIDENCE=0.6
FAIRIFIER_TABLE_FULL_SCAN_ENABLED=true
FAIRIFIER_TABLE_SEARCH_MAX_ROWS=5000
FAIRIFIER_TABLE_SEARCH_MAX_MATCHES=50
```

The `*_MAX_CONTEXT_*`, grep, and table-search limits control how much is exposed
to an agent in one step. They do not remove content from the workspace.
