"""Phase 1 Regression Harness: CER, WER, Critical-Token Recall/Precision, Row Recall & Silent Omissions."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from eval.generate_synthetic import generate_dataset
from medocr.eval_metrics import evaluate_extraction
from medocr.pipeline import extract_document_path
from medocr.schemas import dump_model


def run_evaluation(dataset_dir: Path) -> Dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        generate_dataset(dataset_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    per_doc: List[Dict[str, Any]] = []
    by_source: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for entry in manifest:
        file_path = dataset_dir / entry["file"]
        gt_text = (dataset_dir / entry["ground_truth_file"]).read_text(encoding="utf-8")
        result = extract_document_path(file_path)
        ev = evaluate_extraction(
            gt_text,
            result.full_text,
            needs_human_review=result.needs_human_review,
        )

        row = {
            "id": entry["id"],
            "file": entry["file"],
            "source_type": result.source_type.value,
            "engine_used": result.engine_used,
            "expected_engine": entry["expected_engine"],
            "router_correct": result.engine_used == entry["expected_engine"],
            "cer": ev.cer,
            "wer": ev.wer,
            "char_accuracy": ev.char_accuracy,
            "word_accuracy": ev.word_accuracy,
            "critical_tokens_total": ev.critical_tokens_total,
            "critical_tokens_matched": ev.critical_tokens_matched,
            "critical_token_recall": ev.critical_token_recall,
            "critical_token_precision": ev.critical_token_precision,
            "rows_expected": ev.rows_expected,
            "rows_recovered": ev.rows_recovered,
            "row_recall": ev.row_recall,
            "silent_omissions": ev.silent_omissions,
            "missed_critical_tokens": [dump_model(m) for m in ev.missed_critical_tokens],
            "mean_word_confidence": result.mean_word_confidence,
            "content_coverage": result.content_coverage,
            "unread_regions_total": result.unread_regions_total,
            "needs_human_review": result.needs_human_review,
            "duration_ms": result.processing_metadata.duration_ms,
            "passes_95_gate": (
                ev.passes_95_gate
                and ev.silent_omissions == 0
                and (result.engine_used == entry["expected_engine"])
            ),
        }
        per_doc.append(row)
        by_source[result.source_type.value].append(row)

    def _agg(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(rows)
        tot_crit = sum(r["critical_tokens_total"] for r in rows)
        mat_crit = sum(r["critical_tokens_matched"] for r in rows)
        tot_rows = sum(r["rows_expected"] for r in rows)
        rec_rows = sum(r["rows_recovered"] for r in rows)
        silent_tot = sum(r["silent_omissions"] for r in rows)
        avg_cer = sum(r["cer"] for r in rows) / n if n else 0.0
        avg_wer = sum(r["wer"] for r in rows) / n if n else 0.0
        crit_rec = (mat_crit / tot_crit) if tot_crit else 1.0
        crit_prec = sum(r["critical_token_precision"] for r in rows) / n if n else 1.0
        row_rec = (rec_rows / tot_rows) if tot_rows else 1.0
        return {
            "count": n,
            "avg_cer": round(avg_cer, 5),
            "avg_wer": round(avg_wer, 5),
            "avg_char_accuracy": round(max(0.0, 1.0 - avg_cer), 5),
            "avg_word_accuracy": round(max(0.0, 1.0 - avg_wer), 5),
            "critical_tokens_matched": mat_crit,
            "critical_tokens_total": tot_crit,
            "critical_token_recall": round(crit_rec, 5),
            "critical_token_precision": round(crit_prec, 5),
            "rows_recovered": rec_rows,
            "rows_expected": tot_rows,
            "row_recall": round(row_rec, 5),
            "silent_omissions": silent_tot,
            "avg_duration_ms": round(sum(r["duration_ms"] for r in rows) / n, 2) if n else 0.0,
        }

    overall = _agg(per_doc)
    by_source_summary = {k: _agg(v) for k, v in sorted(by_source.items())}
    all_router_ok = all(r["router_correct"] for r in per_doc)
    gate_passed = (
        all_router_ok
        and overall["silent_omissions"] == 0
        and overall["avg_char_accuracy"] >= 0.95
        and overall["avg_word_accuracy"] >= 0.95
        and overall["critical_token_recall"] >= 0.95
        and overall["row_recall"] >= 0.95
    )

    report = {
        "overall": overall,
        "by_source_type": by_source_summary,
        "all_router_decisions_correct": all_router_ok,
        "sprint_1_gate_passed": gate_passed,
        "documents": per_doc,
    }
    (dataset_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def print_report(report: Dict[str, Any]) -> None:
    print("\n=== MedOCR Phase 1 Regression Results ===")
    header = (
        f"{'Document ID':<28} {'Source':<11} {'CER':>6} {'WER':>6} "
        f"{'CritRec':>8} {'CritPre':>8} {'RowRec':>7} {'Cov':>6} {'Silent':>6} {'Gate':>5}"
    )
    print(header)
    print("-" * len(header))
    for d in report["documents"]:
        print(
            f"{d['id']:<28} {d['source_type']:<11} "
            f"{d['cer']*100:>5.2f}% {d['wer']*100:>5.2f}% "
            f"{d['critical_token_recall']*100:>7.2f}% {d['critical_token_precision']*100:>7.2f}% "
            f"{d['row_recall']*100:>6.1f}% {d['content_coverage']*100:>5.1f}% "
            f"{d['silent_omissions']:>6d} {'PASS' if d['passes_95_gate'] else 'FAIL':>5}"
        )
        if d["missed_critical_tokens"]:
            print(f"   -> Missed criticals (review={d['needs_human_review']}): {d['missed_critical_tokens']}")

    ov = report["overall"]
    print(
        f"\nOVERALL (n={ov['count']}): CharAcc={ov['avg_char_accuracy']*100:.2f}%, "
        f"WordAcc={ov['avg_word_accuracy']*100:.2f}%, "
        f"CritRecall={ov['critical_token_recall']*100:.2f}% ({ov['critical_tokens_matched']}/{ov['critical_tokens_total']}), "
        f"CritPrec={ov['critical_token_precision']*100:.2f}%, "
        f"RowRecall={ov['row_recall']*100:.2f}% ({ov['rows_recovered']}/{ov['rows_expected']}), "
        f"SilentOmissions={ov['silent_omissions']}, "
        f"Gate={'PASS' if report['sprint_1_gate_passed'] else 'FAIL'}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MedOCR Phase 1 regression harness.")
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).parent / "synthetic_data")
    parser.add_argument("--regenerate", action="store_true")
    parser.add_argument("--enforce-gate", action="store_true")
    args = parser.parse_args()

    if args.regenerate or not (args.dataset_dir / "manifest.json").exists():
        generate_dataset(args.dataset_dir)

    report = run_evaluation(args.dataset_dir)
    print_report(report)
    return 0 if (not args.enforce_gate or report["sprint_1_gate_passed"]) else 1


if __name__ == "__main__":
    sys.exit(main())
