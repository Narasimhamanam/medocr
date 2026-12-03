"""FastAPI REST API and built-in verification Web UI for MedOCR."""

import base64
import inspect
import uuid
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.templating import Jinja2Templates

from medocr import SCHEMA_VERSION, __version__
from medocr.config import get_settings
from medocr.eval_metrics import evaluate_extraction
from medocr.exporters.pdf_report import render_result_pdf
from medocr.jobs import EphemeralJobManager
from medocr.logging_config import configure_logging
from medocr.metrics import metrics_store
from medocr.pipeline import extract_document_bytes, get_registry
from medocr.router import UnsupportedMediaError
from medocr.schemas import (
    DocumentResult,
    JobState,
    JobStatusResponse,
    JobSubmissionResponse,
    dump_model,
)
from medocr.security import log_audit_event, verify_api_key

settings = get_settings()
configure_logging(settings.log_level)

TEMPLATES_DIR = Path(__file__).parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
_NEW_TEMPLATE_API = "request" in inspect.signature(templates.TemplateResponse).parameters

app = FastAPI(
    title="MedOCR Standalone Medical Extraction API",
    version=__version__,
    description=(
        "Self-hosted, API-first medical document text-extraction and OCR platform. "
        "Phase 1: Digital PDFs, DOCX, and clean digital-text images."
    ),
)

job_manager = EphemeralJobManager(max_workers=settings.max_workers)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    return RedirectResponse(url="/ui")


@app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
def test_ui(request: Request) -> HTMLResponse:
    """Built-in FastAPI verification UI for file upload, accuracy checking, and JSON/PDF export."""
    cfg = get_settings()
    ctx: Dict[str, Any] = {
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "require_api_key": cfg.require_api_key,
        "default_dev_key": (
            cfg.valid_api_keys[0]
            if cfg.env == "development" and cfg.valid_api_keys
            else ""
        ),
    }
    if _NEW_TEMPLATE_API:
        return templates.TemplateResponse(request=request, name="index.html", context=ctx)
    return templates.TemplateResponse("index.html", {"request": request, **ctx})  # type: ignore[call-overload]


@app.get("/health", tags=["observability"])
def health_check() -> Dict[str, Any]:
    """Liveness and registered engine status check."""
    return {
        "status": "ok",
        "service": "medocr",
        "version": __version__,
        "schema_version": SCHEMA_VERSION,
        "engines": get_registry().list_engines(),
    }


@app.get("/metrics", tags=["observability"])
def get_metrics(actor: str = Depends(verify_api_key)) -> Dict[str, Any]:
    """Non-PHI operational metrics."""
    _ = actor
    return metrics_store.snapshot()


@app.post(
    "/v1/extract",
    response_model=DocumentResult,
    tags=["extraction"],
    summary="Synchronously extract text from a digital PDF, DOCX, or clean image",
)
async def extract_sync(
    file: UploadFile = File(...),
    output_format: Literal["json", "pdf"] = Query(default="json"),
    engine: str = Query(default="auto"),
    actor: str = Depends(verify_api_key),
) -> Any:
    request_id = str(uuid.uuid4())
    data = await file.read()
    try:
        result, _ = extract_document_bytes(data, file.filename or "document", engine_override=engine)
    except (UnsupportedMediaError, ValueError) as exc:
        metrics_store.record_error("v1_extract")
        log_audit_event(
            request_id=request_id,
            actor_hash=actor,
            action="v1_extract",
            outcome="rejected",
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    metrics_store.record_extraction(
        source_type=result.source_type.value,
        duration_ms=result.processing_metadata.duration_ms,
        needs_human_review=result.needs_human_review,
        endpoint="v1_extract",
    )
    log_audit_event(
        request_id=request_id,
        actor_hash=actor,
        action="v1_extract",
        outcome="success",
        source_type=result.source_type.value,
        page_count=result.processing_metadata.page_count,
        duration_ms=result.processing_metadata.duration_ms,
    )

    if output_format == "pdf":
        pdf_bytes = render_result_pdf(result)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="medocr_{result.document_id}.pdf"'
            },
        )
    return result


@app.post(
    "/v1/evaluate",
    tags=["evaluation"],
    summary="Extract a file, optionally score against ground truth, and return JSON + PDF + overlays",
)
async def extract_and_evaluate(
    file: UploadFile = File(...),
    ground_truth: Optional[str] = Form(default=None),
    engine: str = Form(default="auto"),
    actor: str = Depends(verify_api_key),
) -> JSONResponse:
    """Powers the built-in FastAPI Web UI for live accuracy verification and JSON/PDF downloads."""
    request_id = str(uuid.uuid4())
    data = await file.read()
    try:
        result, overlays = extract_document_bytes(
            data, file.filename or "document", include_overlays=True, engine_override=engine
        )
    except (UnsupportedMediaError, ValueError) as exc:
        metrics_store.record_error("v1_evaluate")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
        ) from exc

    evaluation = None
    if ground_truth and ground_truth.strip():
        evaluation = evaluate_extraction(
            ground_truth,
            result.full_text,
            needs_human_review=result.needs_human_review,
        )

    pdf_bytes = render_result_pdf(result, evaluation=evaluation)
    pdf_b64 = base64.b64encode(pdf_bytes).decode("ascii")

    metrics_store.record_extraction(
        source_type=result.source_type.value,
        duration_ms=result.processing_metadata.duration_ms,
        needs_human_review=result.needs_human_review,
        endpoint="v1_evaluate",
    )
    log_audit_event(
        request_id=request_id,
        actor_hash=actor,
        action="v1_evaluate",
        outcome="success",
        source_type=result.source_type.value,
        page_count=result.processing_metadata.page_count,
        duration_ms=result.processing_metadata.duration_ms,
    )

    return JSONResponse(
        content={
            "result": dump_model(result),
            "evaluation": dump_model(evaluation) if evaluation else None,
            "overlays_png_b64": overlays,
            "report_pdf_b64": pdf_b64,
        }
    )


@app.post(
    "/v1/jobs",
    response_model=JobSubmissionResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["async-jobs"],
    summary="Submit a document for asynchronous extraction",
)
async def submit_job(
    file: UploadFile = File(...),
    actor: str = Depends(verify_api_key),
) -> JobSubmissionResponse:
    request_id = str(uuid.uuid4())
    data = await file.read()
    fname = file.filename or "document"
    cfg = get_settings()

    def _task() -> DocumentResult:
        res, _ = extract_document_bytes(data, fname)
        metrics_store.record_extraction(
            source_type=res.source_type.value,
            duration_ms=res.processing_metadata.duration_ms,
            needs_human_review=res.needs_human_review,
            endpoint="v1_jobs",
        )
        return res

    rec = job_manager.submit(_task)
    log_audit_event(
        request_id=request_id,
        actor_hash=actor,
        action="v1_jobs_submit",
        outcome="queued",
    )
    return JobSubmissionResponse(
        job_id=rec.job_id,
        status=rec.status,
        submitted_at=rec.submitted_at,
        expires_in_seconds=cfg.job_retention_seconds,
    )


@app.get(
    "/v1/jobs/{job_id}",
    response_model=JobStatusResponse,
    tags=["async-jobs"],
    summary="Poll async extraction job status and JSON result",
)
def get_job_status(
    job_id: str, actor: str = Depends(verify_api_key)
) -> JobStatusResponse:
    _ = actor
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or already purged under PHI retention policy.",
        )
    return job


@app.get(
    "/v1/jobs/{job_id}/result.pdf",
    tags=["async-jobs"],
    summary="Download completed async job result as a verification PDF report",
)
def get_job_pdf(job_id: str, actor: str = Depends(verify_api_key)) -> Response:
    _ = actor
    job = job_manager.get(job_id)
    if job is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Job not found or already purged under PHI retention policy.",
        )
    if job.status != JobState.COMPLETED or job.result is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Job is not completed (current status: {job.status.value}).",
        )
    pdf_bytes = render_result_pdf(job.result)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="medocr_{job.result.document_id}.pdf"'
        },
    )
