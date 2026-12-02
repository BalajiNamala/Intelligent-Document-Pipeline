from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pytesseract

from document_pipeline import process_document
from document_pipeline.results import PageResult
from evaluation.metrics import score_page, summarize
from evaluation.run_baseline import check_engine, evaluate


ROOT = Path(__file__).resolve().parents[1] / "evaluation/development/full"


class OCRControlTests(unittest.TestCase):
    def test_timeout_and_page_continuation(self):
        with patch("pytesseract.image_to_string", side_effect=[RuntimeError("Tesseract process timeout"), "ok"]) as call:
            doc = process_document(ROOT / "dev-pro-01/scanned.pdf", ocr_timeout=3)
        self.assertEqual([p.failure_kind for p in doc.pages], ["timeout", None])
        self.assertEqual([p.status for p in doc.pages], ["failed", "ok"])
        self.assertEqual(call.call_args.kwargs, {"config": "--psm 3", "timeout": 3})

    def test_explicit_baseline_on_scanned_pdf(self):
        with patch("pytesseract.image_to_string", return_value="text") as call:
            page = process_document(ROOT / "dev-fld-01/scanned.pdf", psm=6).pages[0]
        self.assertEqual(call.call_args.kwargs["config"], "--psm 6")
        self.assertEqual(page.metadata["psm"], 6)

    def test_invalid_psm(self):
        for psm in (0, 11, True, "3"):
            with self.assertRaisesRegex(ValueError, "psm must be 3 or 6"):
                process_document("missing", psm=psm)

    def test_runtime_dependency_failure(self):
        with patch("pytesseract.image_to_string", side_effect=pytesseract.TesseractNotFoundError()):
            page = process_document(ROOT / "dev-fld-01/dev-fld-01-p01.png").pages[0]
        self.assertEqual(page.failure_kind, "dependency")

    def test_invalid_timeout(self):
        for value in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                process_document("missing", ocr_timeout=value)

    def test_preflight_aborts_before_scoring(self):
        for info in [{"tesseract_executable": None}, {"tesseract_executable": "test", "tesseract_version": "tesseract 5.0",
                                                     "english_listed": False}]:
            with TemporaryDirectory() as tmp, patch("evaluation.run_baseline.environment", return_value=info), \
                 patch("evaluation.run_baseline.process_document") as process:
                result = evaluate(ROOT / "manifest.json", Path(tmp), 144)
                process.assert_not_called()
                self.assertEqual(result["preflight"]["failure_kind"], "dependency")
                self.assertNotIn("input_format", result)
                self.assertTrue((Path(tmp) / "report.json").is_file())

    def test_unloadable_language_data(self):
        with patch("evaluation.run_baseline.subprocess.run", side_effect=OSError("bad executable")):
            error = check_engine({"tesseract_executable": "test", "tesseract_version": "tesseract v5.0", "english_listed": True})
        self.assertIn("English OCR probe failed", error)

    def test_completed_ocr_denominators(self):
        ref = {"text": "123", "sensitive_tokens": [], "blocks": []}
        results = [PageResult(1, "124", "tesseract", "ok"), PageResult(2, method="tesseract", failure_kind="timeout"),
                   PageResult(3, "123", "pdf_native", "ok"), None]
        stats = summarize([score_page(ref, p) for p in results])
        self.assertEqual(stats["failure_kinds"], {"dependency": 0, "processing": 1, "timeout": 1})
        self.assertEqual(stats["completed_ocr"]["cer"], 1/3)
        self.assertEqual(stats["completed_ocr"]["pages_with_text_errors"], 1)
        self.assertEqual(stats["cer"], 7/12)
