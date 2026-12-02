from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch

from document_pipeline.openai_provider import OpenAIProvider
from document_pipeline.results import DocumentResult, PageResult
from document_pipeline.structured_extraction import ProviderResponse, TokenUsage
from document_pipeline.summarization import summarize_document


def document(*pages, status="ok"):
    return DocumentResult("memo.pdf", "document-hash", status, pages=list(pages))


def quote(page, text):
    return {"page": page, "quote": text}


def fake(overview=(), key_points=()):
    return Mock(return_value=ProviderResponse(
        {"overview": list(overview), "key_points": list(key_points)}, "fake-model", TokenUsage(30, 8, 38)))


class SummaryTests(unittest.TestCase):
    def test_overview_and_key_points_preserve_page_number_and_offsets(self):
        first = "Operations notice\r\nThe site inspection moved to Tuesday.\r\n"
        second = "The east gate opens at 08:00.\nBring the signed inspection form.\n"
        provider = fake(overview=[quote(1, "The site inspection moved to Tuesday.")],
                        key_points=[quote(2, second.rstrip("\n"))])
        result = summarize_document(document(PageResult(1, first, status="ok"), PageResult(2, second, status="ok")),
                                    provider)
        self.assertEqual((result.status, result.document_id, result.model), ("ok", "document-hash", "fake-model"))
        self.assertEqual(result.usage, TokenUsage(30, 8, 38))
        self.assertGreaterEqual(result.latency_s, result.provider_latency_s)
        self.assertFalse(result.source_incomplete)
        self.assertEqual(provider.call_args.args[0], {1: first, 2: second})
        self.assertEqual(provider.call_args.args[1]["required"], ["overview", "key_points"])
        provider.assert_called_once()
        for excerpt, raw in zip([*result.overview, *result.key_points], (first, second), strict=True):
            self.assertEqual(excerpt.text, raw[excerpt.start:excerpt.end])
        self.assertEqual(result.key_points[0].page_number, 2)

    def test_rejects_unverified_wrong_page_partial_line_and_nonunique_quote(self):
        first = "The work was not approved.\nRepeated line.\nRepeated line.\n"
        second = "The decision was deferred."
        provider = fake(overview=[quote(2, second)], key_points=[
            quote(1, "The work was approved."),
            quote(1, second),
            quote(1, "approved."),
            quote(1, "Repeated line."),
            quote(True, first.partition("\n")[0]),
        ])
        result = summarize_document(document(PageResult(1, first, status="ok"), PageResult(2, second, status="ok")),
                                    provider)
        self.assertEqual(result.status, "partial")
        self.assertFalse(result.source_incomplete)
        self.assertEqual(result.key_points, [])
        self.assertEqual(result.rejected_excerpts, 5)
        self.assertEqual(result.overview[0].text, second)

    def test_partial_source_uses_available_text_and_flags_incomplete_pages(self):
        partial = "Available heading."
        provider = fake(overview=[quote(2, partial)])
        result = summarize_document(document(
            PageResult(1, "Usable source.", status="ok"),
            PageResult(2, partial, status="partial"),
            PageResult(3, "Do not send failed text.", status="failed"),
            PageResult(4, status="empty_text"),
            status="partial"), provider)
        self.assertEqual((result.status, result.reason), ("partial", "incomplete_source"))
        self.assertTrue(result.source_incomplete)
        self.assertEqual(result.incomplete_pages, {2: "partial", 3: "failed", 4: "empty_text"})
        self.assertEqual(provider.call_args.args[0], {1: "Usable source.", 2: partial})

    def test_empty_and_oversize_sources_skip_provider(self):
        provider = fake()
        for doc, expected in [
            (document(PageResult(1, status="failed"), status="failed"), "no_text"),
            (document(PageResult(1, "a" * 24_001, status="ok")), "input_too_large"),
        ]:
            self.assertEqual(summarize_document(doc, provider).status, expected)
        provider.assert_not_called()

    def test_malformed_unverified_and_provider_error_are_distinct(self):
        doc = document(PageResult(1, "Source text.", status="ok"))
        for reply, expected in [
            (ProviderResponse({"overview": ["bad"]}), "invalid_response"),
            (ProviderResponse({"overview": [quote(1, "Unsupported.")], "key_points": []}), "unverified"),
            (ProviderResponse(error="openai_refusal", usage=TokenUsage(6, 1, 7)), "provider_error"),
        ]:
            result = summarize_document(doc, Mock(return_value=reply))
            self.assertEqual((result.status, result.overview, result.key_points), (expected, [], []))
            self.assertEqual(result.usage, reply.usage)

    def test_reuses_openai_adapter_with_summary_instructions_and_configured_model(self):
        chosen = {"overview": [quote(1, "Source text.")], "key_points": []}
        reply = {"status": "completed", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(chosen)}]}]}
        with patch.dict("os.environ", {"OPENAI_API_KEY": "test-only-key"}), \
             patch("document_pipeline.openai_provider.urlopen", return_value=BytesIO(json.dumps(reply).encode())) as send:
            result = summarize_document(document(PageResult(1, "Source text.", status="ok")),
                                        OpenAIProvider(model="custom-model"))
        body = json.loads(send.call_args.args[0].data)
        self.assertEqual(body["model"], "custom-model")
        self.assertIn("selecting exact excerpts", body["instructions"])
        self.assertEqual(body["text"]["format"]["name"], "document_summary")
        self.assertTrue(body["text"]["format"]["strict"])
        self.assertEqual(result.status, "ok")
