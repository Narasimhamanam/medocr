# MedOCR — Standalone Medical Document Extraction Platform (Sprint 1 / Phase 1)

Self-hosted, API-first medical text-extraction and OCR service built with **Python 3.11+, FastAPI, and Pydantic v2**.

## Phase 1 Scope (Digital Content Only)
- **Digital PDFs (embedded text)** → Native text, word bounding boxes, and tables via `pdfplumber` (never runs OCR when embedded text exists).
- **DOCX documents** → Native XML extraction of headers, paragraphs, tables, and footers in reading order via `python-docx`.
- **Clean digital-text images (`PNG`, `JPG`, `JPEG`) & image-only PDFs** → Self-hosted **Tesseract 5** (CPU-only, English, zero third-party cloud APIs).
- **Outputs**: Versioned `/v1` JSON schema **and** downloadable verification PDF report.
- **Built-in FastAPI Web UI (`/ui`)**: Upload files, paste ground truth for live CER / WER / Critical-Token Exact-Match scoring, inspect bounding-box overlays, and download JSON + PDF.

## Quick Start (Local CPU)
```bash
# 1. Install system dependencies (Ubuntu/Debian)
sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng poppler-utils

# 2. Install Python dependencies
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 3. Run the service & open the Web UI
PYTHONPATH=src uvicorn medocr.api:app --host 127.0.0.1 --port 8000 --reload
# Open http://127.0.0.1:8000/ui  (OpenAPI docs at http://127.0.0.1:8000/docs)
```

## Quick Start (Docker)
```bash
docker compose up --build
```

## Running Tests & Evaluation Harness
```bash
# Unit & integration tests
PYTHONPATH=src pytest -v

# Generate synthetic digital medical dataset and run Phase 1 evaluation gate (>=95%)
PYTHONPATH=src:. python eval/run_eval.py --enforce-gate
```

## Compliance Verification Checklist (DPDP Act & HIPAA)
Before handling real patient PHI in production, review these controls with a healthcare compliance specialist:
1. **Encryption in transit**: Terminate TLS 1.3 via reverse proxy (Nginx/Caddy/ALB) in front of Uvicorn; never expose plain HTTP over a network.
2. **Encryption at rest**: Keep temporary files on encrypted volumes or `tmpfs` (configured in `docker-compose.yml`), and enable full-disk encryption on the host.
3. **DPDP Act (India)**: Implement verifiable user consent records, purpose limitation, data principal erasure workflows, and breach-notification procedures outside this stateless extraction service.
4. **HIPAA (if applicable)**: Execute Business Associate Agreements (BAAs) for hosting infrastructure, enforce role-based access control (RBAC) + key rotation, and ship non-PHI audit logs to immutable WORM storage.
5. **Human-in-the-loop sign-off**: Enforce clinician/reviewer sign-off whenever `needs_human_review` is `true` before any downstream clinical decision.
