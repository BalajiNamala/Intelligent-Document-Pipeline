from collections import Counter
from itertools import product
import unittest

from document_pipeline.results import PageResult
from evaluation.metrics import edit_distance, literal_counts, longest_common_subsequence_length, score_page, summarize


def reference(text, literal):
    positions = [i for i in range(len(text)) if text.startswith(literal, i)]
    return {"text": text, "blocks": [{"block_id": "b", "text": text}],
            "sensitive_tokens": [{"block_id": "b", "start": pos, "end": pos + len(literal),
                                  "text": literal, "occurrence_id": str(pos)} for pos in positions]}


def annotated_lines(*lines):
    blocks = [{"block_id": str(i), "text": text} for i, text in enumerate(lines)]
    return {"text": "\n".join(lines), "blocks": blocks,
            "sensitive_tokens": [{"block_id": b["block_id"], "start": 0, "end": len(b["text"]),
                                  "text": b["text"], "occurrence_id": b["block_id"]} for b in blocks]}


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

    def test_whole_value_alignment_and_repeated_candidates(self):
        cases = [
            (("10", "20", "30"), "20 10 30", 2, 3, 1),
            (("1.01", "1.02"), "1.02 1.03", 1, 1, 0),
            (("10", "20", "10"), "10 10 20 10", 3, 3, None),
            (("10", "20", "10"), "10 20", 2, 2, None),
            (("2",), "12 -2 +2 −2 2.5 A-2 /2 2/A", 0, 0, None),
            (("10", "10 kg"), "10\tkg.", 1, 1, None),
        ]
        for values, output, ordered, exact, legacy in cases:
            with self.subTest(reference=values, output=output):
                row = score_page(annotated_lines(*values), PageResult(1, output, status="ok"))
                self.assertEqual(row["whole_value_ordered_matched"], ordered)
                self.assertEqual(row["whole_value_ordered_recall"], ordered / len(values))
                self.assertEqual(sum(row["literal_counts"].values()), exact)
                if legacy is not None:
                    self.assertEqual(len(row["matched_occurrences"]), legacy)

    def test_reference_order_uses_block_sequence_and_offsets(self):
        ref = annotated_lines("10 20", "30")
        ref["sensitive_tokens"][0].update(text="20", start=3, end=5)
        ref["sensitive_tokens"].extend([dict(ref["sensitive_tokens"][0], text="10", start=0, end=2,
                                             occurrence_id="first")])
        self.assertEqual(score_page(ref, PageResult(1, "10 20 30", status="ok"))["whole_value_ordered_matched"], 3)
        ref["sensitive_tokens"][0]["end"] = 4
        with self.assertRaisesRegex(ValueError, "Invalid reference span"):
            score_page(ref, PageResult(1, "10 20 30", status="ok"))

    def test_whole_value_aggregation_preserves_page_boundaries_and_failures(self):
        ref = annotated_lines("10", "20")
        pages = [
            score_page(ref, PageResult(1, "20 10 20", "tesseract", "ok")),
            score_page(ref, None),
            score_page(ref, PageResult(3, "10 20", "tesseract", "failed")),
            score_page(annotated_lines(), PageResult(4, "10 20", "tesseract", "ok")),
        ]
        result = summarize(pages)
        self.assertEqual([p["whole_value_ordered_matched"] for p in pages], [2, 0, 0, 0])
        self.assertIsNone(pages[3]["whole_value_ordered_recall"])
        self.assertIsNone(summarize([pages[3]])["whole_value_ordered_recall"])
        self.assertEqual(result["whole_value_ordered_matched"], 2)
        self.assertEqual(result["whole_value_ordered_recall"], 2 / 6)
        self.assertEqual(result["completed_ocr"]["whole_value_ordered_recall"], 1)

    def test_whole_value_matches_never_exceed_exact_literal_counts(self):
        sequences = [seq for size in range(5) for seq in product(("10", "20"), repeat=size)]
        for ref, observed in product(sequences, repeat=2):
            exact = sum(literal_counts(" ".join(observed), Counter(ref)).values())
            self.assertLessEqual(longest_common_subsequence_length(ref, observed), exact, (ref, observed))
