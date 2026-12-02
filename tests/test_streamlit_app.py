from http.client import IncompleteRead
import json
import os
from pathlib import Path
import shutil
import unittest
from unittest.mock import MagicMock, patch

import pytesseract

from document_pipeline.openai_provider import OpenAIProvider
from document_pipeline.results import DocumentResult, PageResult
from document_pipeline.structured_extraction import ProviderResponse, TokenUsage

try:
    from streamlit.testing.v1 import AppTest
except ModuleNotFoundError as error:
    if error.name != "streamlit":
        raise
    AppTest = None


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "evaluation" / "development" / "full" / "dev-pro-01"


@unittest.skipIf(AppTest is None, "Install requirements-ui.txt for Streamlit tests")
class StreamlitTests(unittest.TestCase):
    def launch(self, name, data, mime):
        app = AppTest.from_file(str(ROOT / "streamlit_app.py")).run()
        self.assertTrue(app.button(key="process_document").disabled)
        app.file_uploader[0].set_value((name, data, mime)).run()
        self.assertEqual(len(app.metric), 0)
        app.button(key="process_document").click().run()
        self.assertFalse(app.exception)
        return app

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    def test_native_pdf_page_selection_and_export_without_key(self):
        from streamlit_app import results_json

        app = self.launch("Résumé.pdf", (SOURCE / "native.pdf").read_bytes(), "application/pdf")
        self.assertEqual(app.metric[1].value, "2")
        self.assertTrue(app.button(key="extract_fields").disabled)
        self.assertTrue(app.button(key="generate_summary").disabled)
        first_text = app.code[0].value
        app.selectbox(key="page_number").select(2).run()
        self.assertFalse(app.exception)
        second_text = app.code[0].value
        self.assertNotEqual(first_text, second_text)
        exported = json.loads(results_json(app.session_state["workspace"]))
        self.assertEqual(exported["document"]["source_file"], "Résumé.pdf")
        self.assertEqual([p["raw_text"] for p in exported["document"]["pages"]], [first_text, second_text])
        self.assertEqual(exported["document"]["pages"][1]["method"], "pdf_native")
        self.assertEqual(exported["source_coverage"]["status"], "text_recovered")
        self.assertEqual(exported["source_coverage"]["pages_with_text"], [1, 2])
        self.assertIsNone(exported["summary"])
        self.assertEqual(app.get("download_button")[0].proto.label, "Download results JSON")

    @unittest.skipUnless(shutil.which(pytesseract.pytesseract.tesseract_cmd), "Tesseract executable required")
    def test_image_and_scanned_pdf_uploads_use_ocr(self):
        for name, mime, pages in (("dev-pro-01-p01.png", "image/png", "1"),
                                  ("scanned.pdf", "application/pdf", "2")):
            with self.subTest(name=name):
                app = self.launch(name, (SOURCE / name).read_bytes(), mime)
                self.assertEqual(app.metric[1].value, pages)
                self.assertTrue(app.code[0].value.strip())
                self.assertTrue(any("Tesseract OCR" in caption.value for caption in app.caption))

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    def test_optional_results_clear_on_schema_change_and_upload(self):
        import streamlit as st

        raw = ("INVOICE\nInvoice number: 0017-A\nSupplier: Northbell Supply\n"
               "Bill to: Example Workshop\nInvoice date: 2032-04-16\nTotal: USD 1,248.00\nCurrency: USD")
        document = DocumentResult("stage", status="ok", pages=[PageResult(1, raw, status="ok")])
        usage = TokenUsage(120, 42, 162)
        fields = {"invoice_number": [{"page": 1, "literal": "0017-A", "quote": "Invoice number: 0017-A"}],
                  "supplier": [], "invoice_date": [], "invoice_total": [], "currency": []}
        summary = {"overview": [{"page": 1, "quote": "Supplier: Northbell Supply"}],
                   "key_points": [{"page": 1, "quote": "Total: USD 1,248.00"}]}
        responses = [ProviderResponse(fields, "fake-model", usage), ProviderResponse(summary, "fake-model", usage)]
        with patch("document_pipeline.process_document", return_value=document) as process, \
                patch.object(OpenAIProvider, "__call__", side_effect=responses) as provider, \
                patch.object(st, "download_button", wraps=st.download_button) as download:
            app = self.launch("invoice.png", b"test image", "image/png")
            self.assertEqual(app.metric[0].value, "Invoice")
            provider.assert_not_called()
            app.button(key="extract_fields").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(provider.call_count, 1)
            self.assertIn("Invoice number: 0017-A", [code.value for code in app.code])
            self.assertTrue(any("Required fields to review" in warning.value for warning in app.warning))
            app.button(key="generate_summary").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(provider.call_count, 2)
            self.assertIn("Supplier: Northbell Supply", [code.value for code in app.code])
            self.assertTrue(any("Total 162" in caption.value for caption in app.caption))

            exported = json.loads(download.call_args.args[1])
            self.assertEqual(exported["structured"]["fields"]["invoice_number"]["status"], "found")
            self.assertEqual(exported["summary"]["key_points"][0]["page_number"], 1)
            self.assertEqual(exported["summary"]["usage"]["total_tokens"], 162)

            # Automatic resolved to Invoice. Even selecting Invoice explicitly
            # clears the result, as does switching to another schema or back.
            for selection in ("Invoice", "Business correspondence", "Automatic"):
                with self.subTest(schema=selection):
                    app.selectbox(key="schema_choice").select(selection).run()
                    self.assertFalse(app.exception)
                    self.assertEqual(provider.call_count, 2)
                    process.assert_called_once()
                    self.assertFalse(any("Result schema" in caption.value for caption in app.caption))
                    self.assertFalse(any("Invoice number source evidence" == item.label for item in app.expander))
                    self.assertIn(raw, [code.value for code in app.code])
                    self.assertEqual(app.metric[0].value, "Invoice")
                    self.assertIn("Supplier: Northbell Supply", [code.value for code in app.code])
                    self.assertEqual(json.loads(download.call_args.args[1]), dict(exported, structured=None))

            app.file_uploader[0].set_value(("invoice.png", b"different image", "image/png")).run()
            self.assertFalse(app.exception)
            self.assertEqual(provider.call_count, 2)
            self.assertEqual(len(app.metric), 0)
            self.assertEqual(len(app.get("download_button")), 0)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    def test_ambiguous_date_shows_both_normalized_values_and_one_source_quote(self):
        quote = "Invoice date: 03/04/2032"
        document = DocumentResult("stage", status="ok", pages=[PageResult(1, quote, status="ok")])
        fields = {"invoice_date": [{"page": 1, "literal": "03/04/2032", "quote": quote}],
                  "invoice_number": [], "supplier": [], "invoice_total": [], "currency": []}
        with patch("document_pipeline.process_document", return_value=document), \
                patch.object(OpenAIProvider, "__call__", return_value=ProviderResponse(fields)):
            app = self.launch("invoice.png", b"test image", "image/png")
            app.selectbox(key="schema_choice").select("Invoice").run()
            app.button(key="extract_fields").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Possible values · 2032-03-04 · 2032-04-03", [item.value for item in app.text])
            evidence = next(item for item in app.expander if item.label == "Invoice date source evidence")
            self.assertEqual([item.value for item in evidence.code], [quote])
            date_field = app.session_state["workspace"].structured.fields["invoice_date"]
            self.assertEqual(date_field.status, "ambiguous")
            self.assertIsNone(date_field.value)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    def test_textless_page_shows_shared_uncertainty_and_allows_usable_results(self):
        import streamlit as st

        raw = "INVOICE\nInvoice number: 0017-A\nSupplier: Northbell Supply\nTotal: 1,248.00"
        document = DocumentResult("stage", status="ok", pages=[
            PageResult(1, raw, status="ok"),
            PageResult(2, " \n", method="tesseract", status="empty_text"),
        ])
        fields = {
            "invoice_number": [{"page": 1, "literal": "0017-A", "quote": "Invoice number: 0017-A"}],
            "supplier": [{"page": 1, "literal": "Northbell Supply", "quote": "Supplier: Northbell Supply"}],
            "invoice_total": [{"page": 1, "literal": "1,248.00", "quote": "Total: 1,248.00"}],
            "invoice_date": [], "currency": [],
        }
        summary = {"overview": [{"page": 1, "quote": "Supplier: Northbell Supply"}], "key_points": []}
        responses = [ProviderResponse(fields), ProviderResponse(summary)]
        with patch("document_pipeline.process_document", return_value=document), \
                patch.object(OpenAIProvider, "__call__", side_effect=responses) as provider, \
                patch.object(st, "download_button", wraps=st.download_button) as download:
            app = self.launch("invoice.pdf", b"test document", "application/pdf")
            app.selectbox(key="schema_choice").select("Invoice").run()
            app.button(key="extract_fields").click().run()
            app.button(key="generate_summary").click().run()
            app.selectbox(key="page_number").select(2).run()
            self.assertFalse(app.exception)
            self.assertEqual(provider.call_count, 2)
            self.assertEqual([call.args[0] for call in provider.call_args_list], [{1: raw}, {1: raw}])

            exported = json.loads(download.call_args.args[1])
            coverage = exported["source_coverage"]
            self.assertEqual(coverage["status"], "limited")
            self.assertEqual(coverage["pages_with_text"], [1])
            self.assertEqual(coverage["empty_text_pages"], [2])
            self.assertEqual(coverage["failed_pages"], [])
            self.assertIn(coverage["message"], [warning.value for warning in app.warning])
            self.assertTrue(any("blank or unreadable" in info.value for info in app.info))
            self.assertEqual(exported["document"]["status"], "ok")
            self.assertEqual(exported["document"]["pages"][1]["raw_text"], " \n")
            self.assertEqual(exported["structured"]["status"], "ok")
            self.assertEqual(exported["summary"]["status"], "partial")
            self.assertEqual(exported["summary"]["incomplete_pages"], {"2": "empty_text"})

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    def test_partial_source_and_provider_error_are_visible(self):
        from streamlit_app import results_json

        raw = "Shipping resumes on Monday."
        document = DocumentResult("stage", status="partial", pages=[
            PageResult(1, raw, status="partial", warnings=["Some image text was unavailable"]),
            PageResult(2, status="failed", error="Page could not be rendered"),
        ])
        summary = {"overview": [{"page": 1, "quote": raw}], "key_points": []}
        responses = [ProviderResponse(summary), ProviderResponse(error="openai_connection_failed")]
        with patch("document_pipeline.process_document", return_value=document), \
                patch.object(OpenAIProvider, "__call__", side_effect=responses):
            app = self.launch("partial.pdf", b"test document", "application/pdf")
            app.button(key="generate_summary").click().run()
            self.assertFalse(app.exception)
            coverage = json.loads(results_json(app.session_state["workspace"]))["source_coverage"]
            self.assertIn(coverage["message"], [warning.value for warning in app.warning])
            self.assertEqual(coverage["partial_pages"], [1])
            self.assertEqual(coverage["failed_pages"], [2])
            self.assertEqual(coverage["empty_text_pages"], [])
            self.assertIn(raw, [code.value for code in app.code])
            app.button(key="generate_summary").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("connection failed" in error.value for error in app.error))

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    def test_interrupted_http_response_keeps_local_results_and_download(self):
        import streamlit as st

        response = MagicMock()
        response.__enter__.return_value.read.side_effect = IncompleteRead(b'{"status":')
        with patch("document_pipeline.openai_provider.urlopen", return_value=response) as send, \
                patch.object(st, "download_button", wraps=st.download_button) as download:
            app = self.launch("memo.pdf", (SOURCE / "native.pdf").read_bytes(), "application/pdf")
            original = json.loads(download.call_args.args[1])
            app.selectbox(key="schema_choice").select("Invoice").run()
            for button_key, result_key in (("extract_fields", "structured"), ("generate_summary", "summary")):
                with self.subTest(action=button_key):
                    app.button(key=button_key).click().run()
                    self.assertFalse(app.exception)
                    self.assertTrue(any("OpenAI response was interrupted" in error.value for error in app.error))
                    self.assertEqual(len(app.get("download_button")), 1)
                    exported = json.loads(download.call_args.args[1])
                    for key in ("document", "classification", "source_coverage"):
                        self.assertEqual(exported[key], original[key])
                    self.assertEqual(exported[result_key]["status"], "provider_error")
                    self.assertEqual(exported[result_key]["reason"], "openai_response_interrupted")
            self.assertEqual(send.call_count, 2)

    def test_invalid_pdf_shows_error_and_can_export(self):
        from streamlit_app import results_json

        app = self.launch("broken.pdf", b"not a PDF", "application/pdf")
        self.assertTrue(app.error)
        self.assertEqual(app.metric[1].value, "0")
        self.assertTrue(app.button(key="extract_fields").disabled)
        self.assertTrue(app.button(key="generate_summary").disabled)
        self.assertEqual(len(app.get("download_button")), 1)
        exported = json.loads(results_json(app.session_state["workspace"]))
        self.assertEqual(exported["source_coverage"]["status"], "no_usable_text")
