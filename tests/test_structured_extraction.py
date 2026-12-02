from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

from document_pipeline.openai_provider import DEFAULT_MODEL, OpenAIProvider
from document_pipeline.results import DocumentResult, PageResult
from document_pipeline.structured_extraction import (
    SCHEMA_DIR, ProviderResponse, TokenUsage, extract_structured, load_schema,
)
from evaluation.run_structured_extraction import CASES, evaluate


INVOICE = load_schema(SCHEMA_DIR / "invoice.json")
LETTER = load_schema(SCHEMA_DIR / "business_correspondence.json")
TEXT = "Invoice # 0017\nSupplier: Northbell Supply\nBill to: Aster Works\nSubtotal: 42.00\nTotal: USD 48.25"


def document(*texts, status="ok"):
    return DocumentResult("example.pdf", document_id="document-hash", status=status,
                          pages=[PageResult(n, t, status=status) for n, t in enumerate(texts, 1)])


def candidate(literal, quote, page=1):
    return {"literal": literal, "quote": quote, "page": page}


def fake(**values):
    def reply(pages, schema):
        return ProviderResponse({name: values.get(name, []) for name in schema["required"]},
                                "fake-model", TokenUsage(10, 8, 18))
    return Mock(side_effect=reply)


class StructuredExtractionTests(unittest.TestCase):
    def test_classifier_routes_invoice_and_evidence_resolves_to_exact_offsets(self):
        provider = fake(invoice_number=[candidate("0017", "Invoice # 0017")],
                        supplier=[candidate("Northbell Supply", "Supplier: Northbell Supply")],
                        invoice_total=[candidate("48.25", "Total: USD 48.25")])
        result = extract_structured(document(TEXT), provider)
        provider.assert_called_once()
        pages, schema = provider.call_args.args
        self.assertEqual(pages, {1: TEXT})
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual((result.status, result.schema_id, result.schema_version), ("ok", "invoice", 2))
        self.assertEqual(result.document_id, "document-hash")
        self.assertEqual(result.fields["invoice_number"].value, "0017")
        self.assertEqual(result.fields["currency"].status, "missing")
        self.assertEqual(result.usage.total_tokens, 18)
        self.assertEqual(result.model, "fake-model")
        self.assertGreaterEqual(result.latency_s, result.provider_latency_s)
        evidence = result.fields["invoice_total"].candidates[0].evidence
        self.assertEqual((evidence.page_number, TEXT[evidence.start:evidence.end]), (1, "Total: USD 48.25"))

    def test_letter_evidence_on_another_page_and_required_absence(self):
        second = "Sincerely,\r\nMorgan Vale"
        provider = fake(sender=[candidate("Morgan Vale", second, page=2)])
        result = extract_structured(document("Subject: Loading hours", second), provider)
        self.assertEqual(result.schema_id, "business_correspondence")
        self.assertEqual(result.required_unresolved, ["recipient"])
        self.assertEqual((result.status, result.reason), ("needs_review", "required_fields_unresolved"))
        self.assertIsNone(result.fields["recipient"].value)
        self.assertEqual(result.fields["sender"].candidates[0].evidence.page_number, 2)

    def test_sender_allows_blank_lines_but_requires_the_verbatim_quote(self):
        for closing in ("Sincerely,\n\nMorgan Vale", "Sincerely,\r\n \t\r\nMorgan Vale"):
            with self.subTest(closing=closing):
                text = "Dear Site Manager,\n" + closing + "\n"
                result = extract_structured(document(text), fake(sender=[candidate("Morgan Vale", closing)]), LETTER)
                sender = result.fields["sender"]
                self.assertEqual((sender.status, sender.value), ("found", "Morgan Vale"))
                evidence = sender.candidates[0].evidence
                self.assertEqual(text[evidence.start:evidence.end], closing)
                collapsed = fake(sender=[candidate("Morgan Vale", "Sincerely,\nMorgan Vale")])
                self.assertEqual(extract_structured(document(text), collapsed, LETTER).fields["sender"].status,
                                 "unverified")
        closing = "Sincerely,\nForwarded by reception\nMorgan Vale"
        result = extract_structured(document(closing), fake(sender=[candidate("Morgan Vale", closing)]), LETTER)
        self.assertEqual(result.fields["sender"].status, "unverified")

    def test_fabricated_partial_wrong_page_and_subtotal_evidence_are_rejected(self):
        mismatches = [
            candidate("42.00", "Subtotal: 42.00"),
            candidate("42.00", "total: 42.00"),
            candidate("999.99", "Total: 999.99"),
            candidate("48", "Total: USD 48"),
            candidate("48.25", "Total: USD 48.25", page=2),
            candidate("42.00", "Subtotal: 42.00\nTotal: USD 48.25"),
        ]
        for invalid in mismatches:
            with self.subTest(invalid=invalid):
                result = extract_structured(document(TEXT), fake(invoice_total=[invalid]), INVOICE)
                self.assertEqual(result.fields["invoice_total"].status, "unverified")
                self.assertIsNone(result.fields["invoice_total"].value)

    def test_conflicts_ambiguous_dates_and_repeated_quotes(self):
        text = "Date: 03/04/2032\nSubject: Checkpoint\nSubject: Checkpoint\nTo: A\nTo: B"
        provider = fake(date=[candidate("03/04/2032", "Date: 03/04/2032")],
                        recipient=[candidate("A", "To: A"), candidate("B", "To: B")],
                        subject=[candidate("Checkpoint", "Subject: Checkpoint")])
        result = extract_structured(document(text), provider, LETTER)
        for name in ("date", "recipient", "subject"):
            self.assertEqual(result.fields[name].status, "ambiguous")
            self.assertIsNone(result.fields[name].value)
        self.assertEqual([c.value for c in result.fields["date"].candidates], ["2032-03-04", "2032-04-03"])
        self.assertEqual(len({c.evidence.start for c in result.fields["subject"].candidates}), 2)

    def test_decimal_normalization_and_invalid_currency(self):
        provider = fake(invoice_total=[candidate("1,248.00", "Total: 1,248.00")],
                        currency=[candidate("$", "Currency: $")])
        result = extract_structured(document("Total: 1,248.00\nCurrency: $"), provider, INVOICE)
        self.assertEqual(result.fields["invoice_total"].value, "1248.00")
        self.assertEqual(result.fields["currency"].status, "unverified")

    def test_local_conflict_veto_when_model_returns_one_or_no_total(self):
        sources = ("Subtotal: 42.00\r\nTotal: 52.00\r\n",
                   "  Total: 62.00\nInvoice Total: 52.0 USD")
        for items in ([candidate("52.00", "Total: 52.00")], []):
            with self.subTest(items=items):
                provider = fake(invoice_total=items)
                result = extract_structured(document(*sources), provider, INVOICE)
                provider.assert_called_once()
                total = result.fields["invoice_total"]
                self.assertEqual((total.status, total.value), ("ambiguous", None))
                self.assertEqual([(c.value, c.evidence.page_number) for c in total.candidates],
                                 [("52.00", 1), ("62.00", 2)])
                for item in total.candidates:
                    e = item.evidence
                    self.assertEqual(sources[e.page_number - 1][e.start:e.end], e.quote)
                self.assertIn("invoice_total", result.required_unresolved)

    def test_local_scan_does_not_populate_a_missing_total(self):
        text = "Subtotal: 81.00\nTotal: 52.0\nGrand Total: 52.00\nTax: 12.00"
        with_total = fake(invoice_total=[candidate("52.0", "Total: 52.0")])
        found = extract_structured(document(text), with_total, INVOICE).fields["invoice_total"]
        self.assertEqual((found.status, found.value), ("found", "52.0"))
        missing = extract_structured(document(text), fake(), INVOICE).fields["invoice_total"]
        self.assertEqual((missing.status, missing.value, missing.candidates), ("missing", None, ()))

    def test_local_conflict_scan_requires_schema_opt_in(self):
        spec = json.loads((SCHEMA_DIR / "invoice.json").read_text(encoding="utf-8"))
        next(f for f in spec["fields"] if f["name"] == "invoice_total").pop("conflict_check")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "invoice.json"
            path.write_text(json.dumps(spec), encoding="utf-8")
            provider = fake(invoice_total=[candidate("52.0", "Total: 52.0")])
            result = extract_structured(document("Total: 52.0\nTotal: 62.0"), provider, load_schema(path))
        self.assertEqual(result.fields["invoice_total"].value, "52.0")

    def test_abstentions_do_not_call_provider(self):
        for doc, status in ((document("Training notes"), "unsupported_document"),
                            (document("", status="empty_text"), "no_text"),
                            (document(TEXT, status="partial"), "incomplete_source"),
                            (document("a" * 24_001), "input_too_large")):
            provider = fake()
            with self.subTest(status=status):
                self.assertEqual(extract_structured(doc, provider).status, status)
                provider.assert_not_called()

    def test_new_schema_can_use_the_same_engine(self):
        schema = {"id": "receipt", "version": 2, "fields": [
            {"name": "reference", "description": "Printed reference", "type": "text",
             "required": True, "prefix": r"reference:\s*"}]}
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            path.write_text(json.dumps(schema), encoding="utf-8")
            result = extract_structured(document("Reference: R-001"), fake(reference=[
                candidate("R-001", "Reference: R-001")]), load_schema(path))
        self.assertEqual((result.schema_id, result.schema_version, result.status), ("receipt", 2, "ok"))
        self.assertEqual(result.fields["reference"].value, "R-001")

    def test_malformed_response_and_provider_failure_do_not_accept_fields(self):
        for response, status in ((ProviderResponse({"unexpected_field": []}), "invalid_response"),
                                 (ProviderResponse(error="openai_refusal", usage=TokenUsage(9, 2, 11)),
                                  "provider_error")):
            result = extract_structured(document(TEXT), Mock(return_value=response), INVOICE)
            self.assertEqual((result.status, result.fields), (status, {}))
            self.assertEqual(result.usage, response.usage)

    def test_live_evaluation_runner_works_with_fake_provider(self):
        cases = json.loads(CASES.read_text(encoding="utf-8"))
        report = evaluate(cases, fake())
        self.assertEqual(report["expected_fields"], 20)
        self.assertEqual(len(report["documents"]), 4)
        self.assertEqual(report["accepted_fields"], 0)


class OpenAIProviderTests(unittest.TestCase):
    def test_request_uses_responses_schema_and_usage(self):
        reply = {"model": "resolved-model", "status": "completed",
                 "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                 "output": [{"type": "reasoning"}, {"type": "message",
                             "content": [{"type": "output_text", "text": "{\"invoice_total\": []}"}]}]}
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only-key"}), \
             patch("document_pipeline.openai_provider.urlopen", return_value=BytesIO(json.dumps(reply).encode())) as send:
            response = OpenAIProvider("custom-model")({2: "Total: 5"}, {"type": "object"})
        request = send.call_args.args[0]
        body = json.loads(request.data)
        self.assertEqual(request.full_url, "https://api.openai.com/v1/responses")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-only-key")
        self.assertEqual(body["model"], "custom-model")
        self.assertEqual(json.loads(body["input"]), [{"page": 2, "text": "Total: 5"}])
        self.assertEqual(body["text"]["format"], {"name": "document_fields", "type": "json_schema", "strict": True,
                                                 "schema": {"type": "object"}})
        self.assertFalse(body["store"])
        self.assertNotIn("tools", body)
        self.assertEqual(response.candidates, {"invoice_total": []})
        self.assertEqual(response.usage, TokenUsage(10, 5, 15))

    def test_missing_key_makes_no_call(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}), patch("document_pipeline.openai_provider.urlopen") as send:
            response = OpenAIProvider()({}, {})
            send.assert_not_called()
        self.assertEqual((response.model, response.error), (DEFAULT_MODEL, "missing_openai_api_key"))

    def test_http_error_refusal_and_incomplete_response(self):
        bodies = [
            ({"status": "completed", "output": [{"type": "message", "content": [{"type": "refusal"}]}]},
             "openai_refusal"),
            ({"status": "incomplete", "usage": {"input_tokens": 11}}, "openai_response_not_completed"),
        ]
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-only-key"}):
            for body, expected in bodies:
                with patch("document_pipeline.openai_provider.urlopen", return_value=BytesIO(json.dumps(body).encode())):
                    self.assertEqual(OpenAIProvider()({}, {}).error, expected)
            error = HTTPError("https://api.openai.com/v1/responses", 429, "Rate limit", None, BytesIO(b"details"))
            with patch("document_pipeline.openai_provider.urlopen", side_effect=error):
                self.assertEqual(OpenAIProvider()({}, {}).error, "openai_http_429")
