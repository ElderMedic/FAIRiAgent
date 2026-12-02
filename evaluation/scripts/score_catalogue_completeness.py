#!/usr/bin/env python3
"""Field completeness of a run, over all ground-truth fields and over catalogue fields only.

``evaluate_outputs.py`` counts a ground-truth field as covered when the run filled a field of
that name. Most studies in the public collection are annotated with many fields that the FAIR-DS
catalogue does not contain ("assembler", "adapter trimming", ...); a run that only fills
catalogue fields cannot cover them, so the overall figure has a ceiling well below 1. This
report gives both figures: ``all`` (as before) and ``catalogue`` (ground-truth fields whose
label is a term of the FAIR-DS catalogue or of a local package).

    python evaluation/scripts/score_catalogue_completeness.py \
        --results output/.../results/evaluation_results.json --model deepseek_v4.1-flash \
        --out report.json [--md report.md]
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
VALUES = ROOT / "evaluation/datasets/annotated/values"
PACKAGES = ROOT / "evaluation/config/packages"


def catalogue_labels(api: str) -> set[str]:
    terms = json.load(urllib.request.urlopen(f"{api.rstrip('/')}/api/terms", timeout=60))["terms"]
    labels = {label.lower() for label in terms}
    for package in PACKAGES.glob("*.json"):
        labels |= {t["label"].lower() for t in json.loads(package.read_text()).get("metadata", [])}
    return labels


def gt_fields(document_id: str) -> dict[str, set[str]]:
    """Ground-truth field names per ISA sheet (system fields starting with '_' left out)."""
    values = json.loads((VALUES / f"ground_truth_{document_id}_values.json").read_text())
    return {
        sheet: {key for row in body.get("expected_rows", []) for key in row if not key.startswith("_")}
        for sheet, body in values["isa_sheets"].items()
    }


def score_document(document_id: str, completeness: dict, catalogue: set[str]) -> dict:
    # Unique field names across sheets, as the evaluator counts them: a name is covered when
    # it is not missing on at least one sheet that expects it.
    by_sheet = gt_fields(document_id)
    names = set().union(*by_sheet.values())
    missing_by_sheet = {
        sheet: set(info.get("missing_fields", []))
        for sheet, info in (completeness.get("by_isa_sheet") or {}).items()
    }
    missing = {
        name for name in names
        if all(name in missing_by_sheet.get(sheet, set()) for sheet, fields in by_sheet.items() if name in fields)
    }
    all_total = len(names)
    all_cov = len(names - missing)
    in_catalogue = {name for name in names if name.lower() in catalogue}
    cat_total = len(in_catalogue)
    cat_cov = len(in_catalogue - missing)
    outside = sorted(names - in_catalogue)
    return {
        "document_id": document_id,
        "gt_fields": all_total, "covered": all_cov,
        "completeness_all": round(all_cov / all_total, 4) if all_total else None,
        "gt_fields_in_catalogue": cat_total, "covered_in_catalogue": cat_cov,
        "completeness_catalogue": round(cat_cov / cat_total, 4) if cat_total else None,
        "gt_fields_outside_catalogue": len(outside),
        "catalogue_ceiling": round(cat_total / all_total, 4) if all_total else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, required=True, help="evaluation_results.json from evaluate_outputs.py")
    parser.add_argument("--model", required=True, help="key under per_model_results")
    parser.add_argument("--docs", nargs="*", default=None, help="document ids (default: every non-PETase document)")
    parser.add_argument("--fairds", default="http://localhost:8083")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--md", type=Path)
    args = parser.parse_args()

    per_document = json.loads(args.results.read_text())["per_model_results"][args.model]["completeness"]["per_document"]
    docs = args.docs or sorted(d for d in per_document if not d.startswith("petase_"))
    catalogue = catalogue_labels(args.fairds)
    rows = [score_document(d, per_document[d], catalogue) for d in docs if d in per_document]
    mean = lambda key: round(sum(r[key] for r in rows if r[key] is not None) / max(len(rows), 1), 4)
    summary = {"documents": len(rows), "completeness_all": mean("completeness_all"),
               "completeness_catalogue": mean("completeness_catalogue"), "catalogue_ceiling": mean("catalogue_ceiling")}
    args.out.write_text(json.dumps({"summary": summary, "documents": rows}, indent=1))
    if args.md:
        lines = ["| study | GT fields | in catalogue | completeness (all) | completeness (catalogue) |", "|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['document_id']} | {r['gt_fields']} | {r['gt_fields_in_catalogue']} "
                         f"({r['catalogue_ceiling']:.0%}) | {r['completeness_all']:.0%} | {r['completeness_catalogue']:.0%} |")
        lines.append(f"| **mean ({summary['documents']})** | | ({summary['catalogue_ceiling']:.0%}) | "
                     f"{summary['completeness_all']:.0%} | {summary['completeness_catalogue']:.0%} |")
        args.md.write_text("\n".join(lines) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
