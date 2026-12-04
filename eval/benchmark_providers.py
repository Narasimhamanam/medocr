"""
Head-to-head OCR benchmark harness: compare self-hosted MedOCR against
Azure AI Document Intelligence (F0), AWS Textract, and Google Cloud Document AI
on the exact same de-identified test dataset.

IMPORTANT: Run ONLY on synthetic or strictly de-identified test documents (never real PHI)
until vendor DPAs/BAAs and India data-residency regions are configured.

Usage:
    PYTHONPATH=src:. python3 eval/benchmark_providers.py \
        --dataset-dir eval/synthetic_data \
        --providers medocr_local,azure,aws,gcp
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from eval.generate_synthetic import generate_dataset
from medocr.eval_metrics import evaluate_extraction
from medocr.pipeline import extract_document_path

# Published USD cost per 1,000 pages (first-tier, verified official vendor pricing)
EST_COST_PER_1K_PAGES: Dict[str, float] = {
    "medocr_local": 0.00,
    "azure_read": 1.50,
    "azure_layout": 10.00,
    "aws_text": 1.50,
    "aws_tables": 15.00,
    "gcp_ocr": 1.50,
    "gcp_layout": 10.00,
}


def _run_medocr_local(file_path: Path) -> Tuple[str, float, bool]:
    t0 = time.perf_counter()
    res = extract_document_path(file_path)
    return res.full_text, (time.perf_counter() - t0) * 1000.0, res.needs_human_review


def _run_azure_docintel(file_path: Path, model: str = "prebuilt-layout") -> Tuple[str, float, bool]:
    """Call Azure AI Document Intelligence REST API (works with Free F0 500 pages/mo)."""
    endpoint = os.environ.get("AZURE_DOCINTEL_ENDPOINT", "").rstrip("/")
    key = os.environ.get("AZURE_DOCINTEL_KEY", "")
    if not endpoint or not key:
        raise RuntimeError("Set AZURE_DOCINTEL_ENDPOINT and AZURE_DOCINTEL_KEY.")

    url = f"{endpoint}/documentintelligence/documentModels/{model}:analyze?api-version=2024-11-30"
    headers = {"Ocp-Apim-Subscription-Key": key, "Content-Type": "application/octet-stream"}
    data = file_path.read_bytes()

    t0 = time.perf_counter()
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, headers=headers, content=data)
        resp.raise_for_status()
        op_loc = resp.headers["operation-location"]

        result_json: Dict[str, Any] = {}
        for _ in range(45):
            poll = client.get(op_loc, headers={"Ocp-Apim-Subscription-Key": key})
            poll.raise_for_status()
            result_json = poll.json()
            status = result_json.get("status", "").lower()
            if status == "succeeded":
                break
            if status == "failed":
                raise RuntimeError(f"Azure analysis failed: {result_json}")
            time.sleep(0.8)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    content = result_json.get("analyzeResult", {}).get("content", "")
    return content, elapsed_ms, False


def _run_aws_textract(file_path: Path, tables: bool = True) -> Tuple[str, float, bool]:
    """Call AWS Textract (splits multi-page PDFs via pypdf so sync Bytes API works without S3)."""
    import io
    try:
        import boto3  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install boto3 (`pip install boto3`) to benchmark AWS Textract.") from exc

    if file_path.suffix.lower() == ".docx":
        raise RuntimeError("AWS Textract does not accept raw .docx directly (supports PDF/PNG/JPEG/TIFF).")

    client = boto3.client("textract", region_name=os.environ.get("AWS_DEFAULT_REGION", "ap-south-1"))

    # Build list of single-page byte payloads (1 item for images/1-page PDFs; N items for multi-page PDFs)
    payloads: List[bytes] = []
    if file_path.suffix.lower() == ".pdf":
        from pypdf import PdfReader, PdfWriter
        reader = PdfReader(str(file_path))
        for page in reader.pages:
            writer = PdfWriter()
            writer.add_page(page)
            buf = io.BytesIO()
            writer.write(buf)
            payloads.append(buf.getvalue())
    else:
        payloads.append(file_path.read_bytes())

    t0 = time.perf_counter()
    all_lines: List[str] = []
    for raw in payloads:
        if tables:
            resp = client.analyze_document(Document={"Bytes": raw}, FeatureTypes=["TABLES"])
        else:
            resp = client.detect_document_text(Document={"Bytes": raw})
        for b in resp.get("Blocks", []):
            if b.get("BlockType") == "LINE" and b.get("Text"):
                all_lines.append(b["Text"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return "\n".join(all_lines), elapsed_ms, False


def _run_gcp_docai(file_path: Path) -> Tuple[str, float, bool]:
    """Call Google Cloud Document AI (requires google-cloud-documentai + GCP_* env vars)."""
    try:
        from google.cloud import documentai  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install google-cloud-documentai to benchmark Google Document AI.") from exc

    project_id = os.environ.get("GCP_PROJECT_ID", "")
    location = os.environ.get("GCP_LOCATION", "us")
    processor_id = os.environ.get("GCP_PROCESSOR_ID", "")
    if not project_id or not processor_id:
        raise RuntimeError("Set GCP_PROJECT_ID, GCP_LOCATION, GCP_PROCESSOR_ID, and GOOGLE_APPLICATION_CREDENTIALS.")

    mime_map = {
        ".pdf": "application/pdf",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".tiff": "image/tiff",
    }
    mime = mime_map.get(file_path.suffix.lower())
    if not mime:
        raise RuntimeError(f"Unsupported format for Google Document AI: {file_path.suffix}")

    client = documentai.DocumentProcessorServiceClient(
        client_options={"api_endpoint": f"{location}-documentai.googleapis.com"}
    )
    name = client.processor_path(project_id, location, processor_id)
    raw_doc = documentai.RawDocument(content=file_path.read_bytes(), mime_type=mime)

    t0 = time.perf_counter()
    result = client.process_document(request=documentai.ProcessRequest(name=name, raw_document=raw_doc))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return result.document.text or "", elapsed_ms, False


PROVIDERS: Dict[str, Tuple[Callable[[Path], Tuple[str, float, bool]], str]] = {
    "medocr_local": (_run_medocr_local, "medocr_local"),
    "azure_layout": (lambda p: _run_azure_docintel(p, "prebuilt-layout"), "azure_layout"),
    "azure_read": (lambda p: _run_azure_docintel(p, "prebuilt-read"), "azure_read"),
    "aws_tables": (lambda p: _run_aws_textract(p, tables=True), "aws_tables"),
    "aws_text": (lambda p: _run_aws_textract(p, tables=False), "aws_text"),
    "gcp_ocr": (_run_gcp_docai, "gcp_ocr"),
}


def benchmark(dataset_dir: Path, provider_names: List[str]) -> Dict[str, Any]:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        generate_dataset(dataset_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    summary_rows: List[Dict[str, Any]] = []
    skipped: Dict[str, str] = {}

    for pname in provider_names:
        if pname not in PROVIDERS:
            skipped[pname] = f"Unknown provider '{pname}'. Valid: {', '.join(PROVIDERS.keys())}"
            continue
        fn, cost_key = PROVIDERS[pname]
        doc_results: List[Dict[str, Any]] = []
        provider_error: Optional[str] = None

        for entry in manifest:
            fp = dataset_dir / entry["file"]
            gt = (dataset_dir / entry["ground_truth_file"]).read_text(encoding="utf-8")
            try:
                text, ms, review = fn(fp)
            except RuntimeError as exc:
                msg = str(exc)
                # Skip unsupported single file (e.g., .docx on AWS/GCP) vs missing credentials
                if "does not accept" in msg or "Unsupported format" in msg:
                    continue
                provider_error = msg
                break
            ev = evaluate_extraction(gt, text, needs_human_review=review)
            doc_results.append(
                {
                    "id": entry["id"],
                    "cer": ev.cer,
                    "wer": ev.wer,
                    "crit_matched": ev.critical_tokens_matched,
                    "crit_total": ev.critical_tokens_total,
                    "crit_prec": ev.critical_token_precision,
                    "rows_rec": ev.rows_recovered,
                    "rows_exp": ev.rows_expected,
                    "duration_ms": ms,
                }
            )

        if provider_error:
            skipped[pname] = provider_error
            continue
        if not doc_results:
            skipped[pname] = "No compatible documents processed."
            continue

        n = len(doc_results)
        avg_cer = sum(r["cer"] for r in doc_results) / n
        avg_wer = sum(r["wer"] for r in doc_results) / n
        tot_c = sum(r["crit_total"] for r in doc_results)
        mat_c = sum(r["crit_matched"] for r in doc_results)
        tot_r = sum(r["rows_exp"] for r in doc_results)
        rec_r = sum(r["rows_rec"] for r in doc_results)
        avg_ms = sum(r["duration_ms"] for r in doc_results) / n

        summary_rows.append(
            {
                "provider": pname,
                "docs_evaluated": n,
                "char_accuracy": round(max(0.0, 1.0 - avg_cer), 5),
                "word_accuracy": round(max(0.0, 1.0 - avg_wer), 5),
                "critical_recall": round(mat_c / tot_c, 5) if tot_c else 1.0,
                "critical_matched": mat_c,
                "critical_total": tot_c,
                "row_recall": round(rec_r / tot_r, 5) if tot_r else 1.0,
                "avg_latency_ms": round(avg_ms, 1),
                "est_usd_per_1k_pages": EST_COST_PER_1K_PAGES.get(cost_key, 0.0),
            }
        )

    out = {"results": summary_rows, "skipped": skipped}
    (dataset_dir / "benchmark_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MedOCR vs Azure, AWS Textract, and Google Document AI.")
    parser.add_argument("--dataset-dir", type=Path, default=Path(__file__).parent / "synthetic_data")
    parser.add_argument(
        "--providers",
        type=str,
        default="medocr_local,azure_layout,aws_tables,gcp_ocr",
        help="Comma-separated providers: medocr_local,azure_layout,azure_read,aws_tables,aws_text,gcp_ocr",
    )
    args = parser.parse_args()
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]

    print("NOTICE: Use strictly synthetic or de-identified test files when calling third-party APIs.")
    out = benchmark(args.dataset_dir, providers)

    print("\n=== Side-by-Side OCR Provider Benchmark ===")
    hdr = f"{'Provider':<15} {'Docs':>4} {'CharAcc':>8} {'WordAcc':>8} {'CritRec':>9} {'RowRec':>8} {'Avg(ms)':>8} {'$/1k pg':>8}"
    print(hdr)
    print("-" * len(hdr))
    for r in out["results"]:
        print(
            f"{r['provider']:<15} {r['docs_evaluated']:>4d} "
            f"{r['char_accuracy']*100:>7.2f}% {r['word_accuracy']*100:>7.2f}% "
            f"{r['critical_recall']*100:>8.2f}% {r['row_recall']*100:>7.1f}% "
            f"{r['avg_latency_ms']:>8.1f} ${r['est_usd_per_1k_pages']:>6.2f}"
        )
    if out["skipped"]:
        print("\nSkipped providers (configure env vars to enable):")
        for k, reason in out["skipped"].items():
            print(f"  - {k}: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
