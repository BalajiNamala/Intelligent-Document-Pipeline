import math
from threading import Lock
from time import perf_counter

import cv2
import numpy as np
import pypdfium2 as pdfium
from pypdfium2 import raw

from . import ocr
from .results import PageResult


_pdfium_lock = Lock()  # PDFium does not support simultaneous calls on different threads.


def extract_page(page, result, dpi, timeout=ocr.DEFAULT_OCR_TIMEOUT, psm=ocr.DEFAULT_PSM, footer_correction=False):
    width, height = page.get_size()
    result.metadata.update(width_pt=width, height_pt=height, rotation=page.get_rotation())
    result.method = "pdf_native"
    try:
        textpage = page.get_textpage()
        try:
            result.raw_text = textpage.get_text_bounded(errors="strict")
        finally:
            textpage.close()
    except Exception as exc:
        result.warnings.append(f"Native text extraction failed: {exc}")
    if result.raw_text.strip():
        if any(page.get_objects(filter=[raw.FPDF_PAGEOBJ_IMAGE])):
            result.warnings.append("Embedded image content was not transcribed")
        result.status = "partial" if result.warnings else "ok"
        return

    result.method = "tesseract"
    result.metadata.update(render_dpi=dpi, psm=psm)
    if math.ceil(width * dpi / 72) * math.ceil(height * dpi / 72) > 50_000_000:
        raise ValueError("Requested render exceeds the 50 megapixel per-page limit")
    bitmap = page.render(scale=dpi / 72)
    try:
        rgb = np.asarray(bitmap.to_pil().convert("RGB"))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    finally:
        bitmap.close()
    result.metadata.update(height_px=image.shape[0], width_px=image.shape[1])
    ocr.recognize_page(image, result, timeout, psm, footer_correction)
    if result.warnings:
        result.status = "partial"


def read_pdf(path, doc, dpi, timeout, psm, footer_correction=False):
    with _pdfium_lock, pdfium.PdfDocument(path) as pdf:
        doc.metadata.update(page_count=len(pdf), pdf_metadata=pdf.get_metadata_dict(skip_empty=True))
        for index in range(len(pdf)):
            start = perf_counter()
            result = PageResult(index + 1)
            doc.pages.append(result)
            try:
                page = pdf[index]
                try:
                    extract_page(page, result, dpi, timeout, psm, footer_correction)
                finally:
                    page.close()
            except Exception as exc:
                result.record_failure(exc)
            result.latency_s = perf_counter() - start
