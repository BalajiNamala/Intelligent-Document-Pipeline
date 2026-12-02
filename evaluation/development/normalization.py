"""Whitespace and Unicode policy for OCR evaluation copies of individual pages."""

import unicodedata


def normalize_for_ocr(raw_text):
    """Apply NFC, trim outer whitespace and collapse each internal run to one space."""
    return " ".join(unicodedata.normalize("NFC", raw_text).split())
