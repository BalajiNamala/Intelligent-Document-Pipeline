import subprocess
import unittest
from unittest.mock import patch

import numpy as np

from document_pipeline.ocr import OCRDependencyError, OCRTimeoutError, run_text_and_tsv
from document_pipeline.spatial import TextSegment, build_view, footer_order, reconcile, spatial_text
from evaluation.reading_order_geometry import column_order


def boxes(rows):
    text, segments = [], []
    offset = 0
    for number, (top, words) in enumerate(rows):
        for left, word in words:
            text.append(word)
            segments.append(TextSegment(len(segments), offset, offset + len(word),
                                    (left, top, left + .009 * len(word), top + .014), (1, 1, number)))
            offset += len(word) + 1
    return " ".join(text), segments


class ReadingOrderExperimentTests(unittest.TestCase):
    def test_repeated_words_punctuation_and_offsets(self):
        header = "level\tpage_num\tblock_num\tpar_num\tline_num\tleft\ttop\twidth\theight\ttext\n"
        tsv = header + "".join(f"5\t1\t1\t1\t1\t{x}\t8\t8\t6\t{text}\n"
                               for x, text in enumerate(("Total", ":", "Total", "05"), 10))
        raw = "Total:\r\tTotal 05\n"
        segments = reconcile(raw, tsv, 100, 100)
        self.assertEqual([raw[s.start:s.end] for s in segments], ["Total:", "Total", "05"])
        self.assertEqual(reconcile(raw.replace("05", "0.5"), tsv, 100, 100), None)
        details = spatial_text(raw + "missing", tsv, 100, 100)
        self.assertEqual(details.reconciliation, "incomplete_reconciliation")
        self.assertEqual(details.reading_order.text, raw + "missing")
        self.assertFalse(details.reading_order.changed)

    def test_footer_does_not_move_nearby_body_line(self):
        raw, segments = boxes([(.2, [(.10, "Alpha")]), (.94, [(.10, "Page"), (.15, "1")]),
                               (.93, [(.62, "Body")])])
        self.assertEqual(footer_order(raw, segments)[1], "marker_not_isolated_below_body")
        raw, segments = boxes([(.2, [(.10, "Alpha")]), (.94, [(.10, "Page"), (.15, "1")]),
                               (.30, [(.62, "Body")])])
        view = build_view(raw, segments, *footer_order(raw, segments))
        self.assertEqual(view.text, "Alpha Body Page 1")
        self.assertEqual(sorted(view.segment_ids), list(range(len(segments))))

    def test_borderless_table_and_unrelated_panels_abstain(self):
        table = [(.31 + i*.024, [(.10, "rolling"), (.18, "stock"), (.34, "4.4"), (.39, "tons"),
                                 (.60, "pending"), (.69, "review"), (.78, "code"), (.84, "52")])
                 for i in range(5)]
        panels = [(.31 + i*.024, [(.10, "Main"), (.15, "Office"), (.22, "Work"), (.28, "Hours"),
                                  (.60, "Other"), (.67, "Office"), (.74, "Desk"), (.80, "Hours")])
                  for i in range(5)]
        for rows in (table, panels):
            raw, segments = boxes(rows)
            order, reason = column_order(raw, segments)
            self.assertEqual(order, segments)
            self.assertEqual(reason, "no_supported_prose_columns")

    def test_reorders_continuous_two_column_prose(self):
        rows = [(.3 + i*.026, [(.10, "a"), (.12, "left"), (.17, "line"), (.22, "continues"),
                               (.58, "a"), (.60, "right"), (.66, "line"), (.71, "continues")])
                for i in range(4)]
        raw, segments = boxes(rows)
        view = build_view(raw, segments, *column_order(raw, segments))
        self.assertEqual(view.reason, "reordered_columns")
        self.assertEqual(view.text, " ".join(["a left line continues"]*4 + ["a right line continues"]*4))

    def test_subprocess_errors_use_existing_failure_types(self):
        image = np.zeros((8, 8, 3), dtype=np.uint8)
        for error, raised in ((FileNotFoundError("engine not found"), OCRDependencyError),
                              (subprocess.TimeoutExpired("engine", 1), OCRTimeoutError),
                              (subprocess.CalledProcessError(1, "engine", stderr=b"Could not initialize tesseract"),
                               OCRDependencyError)):
            with patch("document_pipeline.ocr.subprocess.run", side_effect=error) as run:
                with self.assertRaises(raised):
                    run_text_and_tsv(image, 1, 3, "engine")
                self.assertEqual(run.call_count, 1)
