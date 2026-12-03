"""Renders visual bounding-box overlays (including unread ink regions) for human verification."""

from __future__ import annotations

import base64
import io
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from medocr.engines.tesseract_ocr import split_stacked_pages
from medocr.schemas import PageResult, SourceType


def render_page_overlay_b64(
    file_path: Path,
    source_type: SourceType,
    page: PageResult,
    *,
    total_pages: int = 1,
) -> Optional[str]:
    """Return a base64 PNG showing extracted token boxes and unread ink regions."""
    img: Optional[Image.Image] = None

    if source_type in (SourceType.IMAGE, SourceType.SCANNED_IMAGE):
        with Image.open(file_path) as loaded:
            rgb = ImageOps.exif_transpose(loaded).convert("RGB")
            if total_pages > 1:
                bgr = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
                parts = split_stacked_pages(bgr)
                idx = page.page_number - 1
                if 0 <= idx < len(parts):
                    rgb_part = cv2.cvtColor(parts[idx], cv2.COLOR_BGR2RGB)
                    img = Image.fromarray(rgb_part).convert("RGBA")
            if img is None:
                img = rgb.convert("RGBA")
    elif source_type in (SourceType.DIGITAL_PDF, SourceType.IMAGE_PDF, SourceType.SCANNED_PDF):
        with tempfile.TemporaryDirectory(prefix="medocr_ovl_") as tmpdir:
            prefix = str(Path(tmpdir) / "p")
            subprocess.run(
                [
                    "pdftoppm",
                    "-png",
                    "-r",
                    "100",
                    "-f",
                    str(page.page_number),
                    "-l",
                    str(page.page_number),
                    str(file_path),
                    prefix,
                ],
                check=True,
                capture_output=True,
                timeout=30,
            )
            pngs = sorted(Path(tmpdir).glob("p-*.png"))
            if pngs:
                with Image.open(pngs[0]) as loaded:
                    img = loaded.convert("RGBA")

    if img is None:
        return None

    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = img.size

    # Draw extracted token bounding boxes
    for tok in page.tokens:
        if tok.bbox is None:
            continue
        x0 = int(tok.bbox.x0 * w)
        y0 = int(tok.bbox.y0 * h)
        x1 = int(tok.bbox.x1 * w)
        y1 = int(tok.bbox.y1 * h)
        if tok.needs_human_review:
            outline = (220, 38, 38, 230)    # Red: flagged for human review
            fill = (220, 38, 38, 50)
        elif tok.is_critical:
            outline = (217, 119, 6, 220)    # Amber: critical medical token
            fill = (245, 158, 11, 35)
        else:
            outline = (22, 163, 74, 165)    # Green: verified token
            fill = (34, 197, 94, 20)
        draw.rectangle([x0, y0, x1, y1], outline=outline, fill=fill, width=2)

    # Draw extracted visual assets (charts, graphs, medical scans) in bold cyan-blue
    for va in page.visual_assets:
        if va.bbox is None:
            continue
        vx0, vy0 = int(va.bbox.x0 * w), int(va.bbox.y0 * h)
        vx1, vy1 = int(va.bbox.x1 * w), int(va.bbox.y1 * h)
        draw.rectangle([vx0, vy0, vx1, vy1], outline=(2, 132, 199, 240), fill=(14, 165, 233, 35), width=3)

    # Draw unread dark-ink regions in bold magenta so missed text cannot go unnoticed
    for ubox in page.unread_regions:
        x0 = int(ubox.x0 * w)
        y0 = int(ubox.y0 * h)
        x1 = int(ubox.x1 * w)
        y1 = int(ubox.y1 * h)
        draw.rectangle([x0, y0, x1, y1], outline=(147, 51, 234, 255), fill=(168, 85, 247, 70), width=3)

    combined = Image.alpha_composite(img, overlay).convert("RGB")
    out = io.BytesIO()
    combined.save(out, format="PNG")
    return base64.b64encode(out.getvalue()).decode("ascii")
