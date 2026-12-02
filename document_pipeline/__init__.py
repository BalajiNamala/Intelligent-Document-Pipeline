"""Public path-based ingestion interface."""

import hashlib
from pathlib import Path
from time import perf_counter

from .ocr import DEFAULT_OCR_TIMEOUT, DEFAULT_PSM, read_image, validate_psm, validate_timeout
from .pdf import read_pdf
from .results import DocumentResult, PageResult


def process_document(path, *, render_dpi=144, ocr_timeout=DEFAULT_OCR_TIMEOUT, psm=DEFAULT_PSM,
                     footer_correction: bool = False) -> DocumentResult:
    validate_timeout(ocr_timeout)
    validate_psm(psm)
    if type(render_dpi) is not int or render_dpi < 1:
        raise ValueError("render_dpi must be a positive integer")
    start = perf_counter()
    path = Path(path)
    result = DocumentResult(str(path))
    try:
        suffix = path.suffix.lower()
        with path.open("rb") as stream:
            result.document_id = hashlib.file_digest(stream, "sha256").hexdigest()
        size = path.stat().st_size
        result.metadata.update(size_bytes=size, extension=suffix)
        if suffix not in {".pdf", ".png", ".jpg", ".jpeg"}:
            result.status, result.error = "unsupported", f"Unsupported extension: {suffix}"
        elif not size:
            result.status, result.error = "empty_file", "Input file is empty"
        else:
            if suffix == ".pdf":
                read_pdf(path, result, render_dpi, ocr_timeout, psm, footer_correction)
            else:
                page = PageResult(1)
                result.pages.append(page)
                result.metadata["page_count"] = 1
                page_start = perf_counter()
                try:
                    read_image(path, page, ocr_timeout, psm, footer_correction)
                except Exception as exc:
                    page.record_failure(exc)
                page.latency_s = perf_counter() - page_start
            statuses = {p.status for p in result.pages}
            if not statuses:
                result.status, result.error = "empty_document", "Document contains zero pages"
            elif statuses == {"failed"}:
                result.error = "All pages failed"
            elif statuses.intersection({"partial", "failed"}):
                result.status = "partial"
            elif statuses == {"empty_text"}:
                result.status = "empty_text"
            else:
                result.status = "ok"
    except FileNotFoundError as exc:
        result.status, result.error = "missing", str(exc)
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    result.latency_s = perf_counter() - start
    return result
