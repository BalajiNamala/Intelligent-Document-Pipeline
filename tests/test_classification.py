import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from document_pipeline import process_document
from document_pipeline.classification import DEFAULT_RULES, classify_document, load_rules
from document_pipeline.ocr import pytesseract
from document_pipeline.results import DocumentResult, PageResult
from evaluation.run_classification import CASES, evaluate


DEV = Path(__file__).resolve().parents[1] / "evaluation/development/full"


def document(*pages, source_file="arbitrary.pdf"):
    return DocumentResult(source_file=source_file, status="ok", pages=list(pages))


class ClassificationTests(unittest.TestCase):
    def test_synthetic_labels_and_reasons_from_reference_text(self):
        report = evaluate(json.loads(CASES.read_text(encoding="utf-8")), load_rules())
        self.assertEqual(report["documents"], 14)
        self.assertEqual(report["label_accuracy"], 1)
        self.assertEqual(report["reason_accuracy"], 1)
        self.assertEqual(report["unsupported_false_accept_rate"], 0)

    def test_page_evidence_preserves_exact_offsets_and_counts_each_cue_once(self):
        pages = [PageResult(1, "  Invoice # IX-04\r\n", status="ok"),
                 PageResult(2, "\nInvoice # IX-04\n", status="ok"),
                 PageResult(3, "\n  Total due: 45.00\n", status="ok")]
        result = classify_document(document(*pages))
        self.assertEqual((result.label, result.scores["invoice"]), ("invoice", 4))
        self.assertEqual([(item.cue_id, item.page_number) for item in result.evidence],
                         [("invoice_number", 1), ("amount_due", 3)])
        for item in result.evidence:
            self.assertEqual(pages[item.page_number - 1].raw_text[item.start:item.end], item.text)

    def test_filenames_and_unusable_pages_do_not_supply_evidence(self):
        misleading = "Invoice\nAmount due: 123"
        result = classify_document(document(
            PageResult(1, misleading, status="partial"), PageResult(2, misleading, status="failed"),
            PageResult(3, " ", status="empty_text"), source_file="invoice.pdf"))
        self.assertEqual((result.label, result.reason, result.evidence), ("unknown", "insufficient_text", ()))
        result = classify_document(document(PageResult(1, "Inspection notes", status="ok"), source_file="invoice.pdf"))
        self.assertEqual((result.label, result.reason), ("unknown", "no_supported_match"))

    def test_required_groups_and_configurable_margin(self):
        body = ("Invoice\nInvoice # IX-04\nBill to: Cedar Office\n"
                "Dear Sam,\nSincerely,\nPerry")
        doc = document(PageResult(1, body, status="ok"))
        self.assertEqual(classify_document(doc).label, "invoice")
        spec = json.loads(DEFAULT_RULES.read_text(encoding="utf-8"))
        spec["minimum_margin"] = 3
        with TemporaryDirectory() as directory:
            path = Path(directory) / "rules.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            result = classify_document(doc, load_rules(path))
            self.assertEqual((result.label, result.reason), ("unknown", "ambiguous"))
            spec["categories"]["invoice"]["required_groups"].append("missing")
            path.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "required group"):
                load_rules(path)
        no_billing = document(PageResult(1, "Invoice\nInvoice number IX-04", status="ok"))
        self.assertEqual(classify_document(no_billing).reason, "no_supported_match")

    def test_native_extraction_supplies_text_to_classifier(self):
        doc = process_document(DEV / "dev-tab-01/native.pdf")
        self.assertEqual(doc.pages[0].method, "pdf_native")
        self.assertEqual(classify_document(doc).reason, "no_supported_match")

    @unittest.skipUnless(shutil.which(pytesseract.pytesseract.tesseract_cmd), "Tesseract executable required")
    def test_synthetic_cases_through_existing_image_ocr(self):
        cases = json.loads(CASES.read_text(encoding="utf-8"))
        report = evaluate(cases, load_rules(), ocr=True)
        self.assertEqual(report["extraction_issues"], 0, report["predictions"])
        self.assertEqual(report["label_accuracy"], 1, report["predictions"])
        self.assertEqual(report["reason_accuracy"], 1, report["predictions"])
