from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import pypdfium2 as pdf
import pytesseract

from document_pipeline import process_document
from document_pipeline.__main__ import main
from document_pipeline.pdf import extract_page
from document_pipeline.results import PageResult


CORPUS = Path(__file__).resolve().parents[1] / "evaluation/development/full"
FORM = CORPUS / "dev-fld-01"


class ExtractionTests(unittest.TestCase):
    def test_invalid_inputs_and_batch_continuation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, data in [("empty.png", b""), ("bad.pdf", b"broken"), ("bad.jpg", b"broken"),
                               ("unknown.txt", b"text")]:
                (root / name).write_bytes(data)
            valid = root / "unrelated-name.pdf"
            shutil.copyfile(FORM / "native.pdf", valid)
            paths = [root / n for n in ("missing.pdf", "empty.png", "bad.pdf", "bad.jpg", "unknown.txt")] + [valid]
            stdout = io.StringIO()
            with patch.object(sys, "argv", ["extract", *map(str, paths)]), redirect_stdout(stdout):
                self.assertEqual(main(), 1)
            docs = [json.loads(s) for s in stdout.getvalue().splitlines()]
            self.assertEqual([d["status"] for d in docs], ["missing", "empty_file", "failed", "failed", "unsupported", "ok"])
            self.assertIn("BF-007/B", docs[-1]["pages"][0]["raw_text"])
            self.assertTrue(all(d["error"] for d in docs[:-1]))

    def test_page_routing_and_configurable_dpi(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "multi.pdf"
            with pdf.PdfDocument.new() as out:
                for name in ("native.pdf", "scanned.pdf"):
                    with pdf.PdfDocument(FORM / name) as source:
                        out.import_pages(source)
                out.save(path)
            with patch("document_pipeline.ocr.recognize_bgr", return_value="Raw\n") as engine:
                result = process_document(path, render_dpi=72)
            self.assertEqual(result.status, "ok")
            self.assertEqual([p.method for p in result.pages], ["pdf_native", "tesseract"])
            self.assertEqual(engine.call_args.args[0].shape, (792, 612, 3))
            self.assertEqual(result.pages[1].raw_text, "Raw\n")

    def test_scanned_pdf_supplies_same_pixels_as_png_at_baseline_dpi(self):
        manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
        for doc in manifest["documents"]:
            root = CORPUS / doc["source_id"]
            with patch("document_pipeline.ocr.recognize_bgr", return_value="test") as engine:
                result = process_document(root / "scanned.pdf")
            self.assertEqual(result.status, "ok")
            for pid, call in zip(doc["page_ids"], engine.call_args_list, strict=True):
                pixels = cv2.imread(str(root / f"{pid}.png"))
                np.testing.assert_array_equal(call.args[0], pixels, err_msg=pid)

    def test_page_error_preserves_later_page(self):
        def fail_first(page, result, dpi, timeout, psm, footer_correction):
            if result.page_number == 1:
                raise RuntimeError("page 1 failed")
            extract_page(page, result, dpi, timeout, psm, footer_correction)
        with patch("document_pipeline.pdf.extract_page", side_effect=fail_first):
            doc = process_document(CORPUS / "dev-pro-01/native.pdf")
        self.assertEqual((doc.status, [p.status for p in doc.pages]), ("partial", ["failed", "ok"]))
        self.assertIn("page 1 failed", doc.pages[0].error)

    def test_native_text_plus_image_is_partial(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "mixed.pdf"
            with pdf.PdfDocument(FORM / "native.pdf") as source:
                page = source[0]
                bitmap = pdf.PdfBitmap.from_pil(Image.new("RGB", (20, 20), "black"))
                obj = pdf.PdfImage.new(source)
                obj.set_bitmap(bitmap)
                obj.set_matrix(pdf.PdfMatrix(100, 0, 0, 100, 20, 20))
                page.insert_obj(obj)
                page.gen_content()
                source.save(path)
                page.close()
                bitmap.close()
            with patch("document_pipeline.ocr.recognize_bgr") as engine:
                doc = process_document(path)
            engine.assert_not_called()
            self.assertEqual((doc.status, doc.pages[0].status), ("partial", "partial"))
            self.assertIn("BF-007/B", doc.pages[0].raw_text)
            self.assertTrue(doc.pages[0].warnings)

    def test_empty_ocr_is_distinct_from_failure(self):
        with patch("document_pipeline.ocr.recognize_bgr", return_value=" \n"):
            doc = process_document(FORM / "scanned.pdf")
        self.assertEqual(doc.status, "empty_text")
        self.assertEqual(doc.pages[0].raw_text, " \n")

    def test_spatial_ocr_is_opt_in_with_raw_fallback(self):
        image = FORM / "dev-fld-01-p01.png"
        with patch("document_pipeline.ocr.run_text_and_tsv", return_value=("Exact\r\n", None, 20, 30)) as both, \
             patch("document_pipeline.ocr.recognize_bgr", return_value="Plain\n") as plain:
            default = process_document(image).pages[0]
            self.assertEqual(default.raw_text, "Plain\n")
            self.assertIsNone(default.spatial)
            both.assert_not_called()
            opted_in = process_document(image, footer_correction=True).pages[0]
        plain.assert_called_once()
        both.assert_called_once()
        self.assertEqual(opted_in.raw_text, "Exact\r\n")
        self.assertEqual(opted_in.spatial.reading_order.text, opted_in.raw_text)
        self.assertEqual(opted_in.spatial.reconciliation, "geometry_unavailable")
        self.assertFalse(opted_in.spatial.reading_order.changed)

    def test_footer_option_preserves_native_pdf_routing(self):
        with patch("document_pipeline.ocr.run_text_and_tsv") as both:
            page = process_document(FORM / "native.pdf", footer_correction=True).pages[0]
        both.assert_not_called()
        self.assertEqual(page.method, "pdf_native")
        self.assertIsNone(page.spatial)

    def test_native_failure_retained_after_fallback(self):
        with pdf.PdfDocument(FORM / "scanned.pdf") as source:
            page = source[0]
            result = PageResult(1)
            with patch.object(page, "get_textpage", side_effect=ValueError("text error")), \
                 patch("document_pipeline.ocr.recognize_bgr", return_value="recovered"):
                extract_page(page, result, 144)
            page.close()
            self.assertEqual((result.status, result.raw_text), ("partial", "recovered"))
            self.assertIn("text error", result.warnings[0])

    @unittest.skipUnless(shutil.which(pytesseract.pytesseract.tesseract_cmd), "Tesseract executable required")
    def test_raw_parity_with_notebook_on_all_pngs(self):
        paths = sorted(CORPUS.glob("*/*.png"))
        self.assertEqual(len(paths), 18)
        for path in paths:
            image = cv2.imread(str(path))
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            expected = pytesseract.image_to_string(Image.fromarray(gray), config="--psm 6")
            actual = process_document(path, psm=6).pages[0]
            self.assertIsNone(actual.error, path)
            self.assertEqual(actual.raw_text, expected, path)
