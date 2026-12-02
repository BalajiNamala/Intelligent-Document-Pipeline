from collections import Counter
import unittest

from document_pipeline.results import PageResult
from evaluation.metrics import edit_distance, literal_counts, score_page, summarize


def reference(text, literal):
    positions = [i for i in range(len(text)) if text.startswith(literal, i)]
    return {"text": text, "blocks": [{"block_id": "b", "text": text}],
            "sensitive_tokens": [{"block_id": "b", "start": pos, "end": pos + len(literal),
                                  "text": literal, "occurrence_id": str(pos)} for pos in positions]}


class MetricTests(unittest.TestCase):
    def test_repeated_occurrence_and_whitespace(self):
        ref = reference("Header BF-007/B\nField\tBF-007/B", "BF-007/B")
        page = PageResult(1, "Header BF-007/B\r\nField missing", status="ok")
        row = score_page(ref, page)
        self.assertEqual(len(row["matched_occurrences"]), 1)
        self.assertEqual(page.raw_text, "Header BF-007/B\r\nField missing")
        self.assertEqual(summarize([row])["sensitive_recall"], 0.5)

    def test_numbers_must_be_whole(self):
        for actual in ("12", "-2", "2.5", "A-2"):
            self.assertEqual(score_page(reference("2", "2"), PageResult(1, actual, status="ok"))["matched_occurrences"], [])

    def test_word_counts_ignore_order_but_track_extra_and_missing(self):
        row = score_page(reference("first second second", "second"),
                         PageResult(1, "second first extra", status="ok"))
        self.assertEqual((row["words_matched"], row["words_missing"], row["words_extra"]), (2, 1, 1))
        self.assertGreater(row["word_edits"], 1)
        self.assertEqual(summarize([row])["word_coverage"], 2 / 3)
        self.assertEqual(summarize([row])["exact_literal_recall"], 0.5)

    def test_literal_boundaries_multiplicity_and_overlaps(self):
        counts = literal_counts("12 -2 2.5 A-2 2. 12.5 kg ID-1/A ID-1/A",
                                Counter({"2": 4, "12.5 kg": 1, "kg": 1, "ID-1/A": 1}))
        self.assertEqual(counts, {"2": 1, "12.5 kg": 1, "ID-1/A": 1})

    def test_literal_counts_do_not_transfer_credit_between_pages(self):
        ref = reference("x 0.50 kg", "0.50 kg")
        rows = [score_page(ref, PageResult(1, "x 0.50 kg 0.50 kg", status="ok")), score_page(ref, None)]
        totals = summarize(rows)
        self.assertEqual(totals["exact_literals_matched"], 1)
        self.assertEqual(totals["exact_literal_recall"], 0.5)

    def test_failures_empty_and_unexpected_pages(self):
        ref = reference("two words", "words")
        rows = [score_page(ref, None), score_page(ref, PageResult(1, error="bad")),
                score_page(None, PageResult(3, "extra", status="ok"))]
        report = summarize(rows)
        self.assertEqual((report["missing"], report["failed"], report["extra"], report["failure_rate"]), (1, 1, 1, 1))
        self.assertEqual((report["word_edits"], report["reference_words"], report["wer"]), (5, 4, 1.25))
        blank = score_page(reference("", "unused"), PageResult(1, "x", status="ok"))
        self.assertEqual(blank["char_edits"], 1)
        self.assertIsNone(summarize([blank])["cer"])
        self.assertEqual(edit_distance("kitten", "sitting"), 3)
