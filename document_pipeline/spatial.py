"""OCR text spans, normalized source geometry, and the optional footer view."""

import csv
from dataclasses import dataclass
from io import StringIO
import re
from statistics import median


@dataclass(frozen=True)
class TextSegment:
    id: int
    start: int
    end: int
    box: tuple[float, float, float, float]  # Visible page fractions, top-left origin.
    line_id: tuple[int, int, int]


@dataclass(frozen=True)
class ReadingOrderView:
    text: str
    segment_ids: list[int]
    reason: str
    changed: bool


@dataclass(frozen=True)
class SpatialText:
    render_px: tuple[int, int]
    reconciliation: str
    segments: list[TextSegment]
    reading_order: ReadingOrderView


def reconcile(raw, tsv, width, height):
    """Require complete agreement in non-whitespace characters and source order."""
    offsets = [i for i, char in enumerate(raw) if not char.isspace()]
    compact = "".join(raw[i] for i in offsets)
    cursor, segments = 0, []
    try:
        reader = csv.DictReader(StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
        if not set(("level", "text", "page_num", "left", "top", "width", "height",
                    "block_num", "par_num", "line_num")).issubset(reader.fieldnames or ()):
            return None
        for row in reader:
            if row["level"] != "5":
                continue
            text = "".join(row["text"].split())
            if not text:
                continue
            if row["page_num"] != "1" or not compact.startswith(text, cursor):
                return None
            start, end = offsets[cursor], offsets[cursor + len(text) - 1] + 1
            cursor += len(text)
            x, y, w, h = (int(row[key]) for key in ("left", "top", "width", "height"))
            if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
                return None
            box = (x/width, y/height, (x+w)/width, (y+h)/height)
            line_id = tuple(int(row[key]) for key in ("block_num", "par_num", "line_num"))
            if segments and segments[-1].end == start:
                prev = segments.pop()
                if prev.line_id != line_id:
                    return None
                box = union([prev.box, box])
                start = prev.start
            segments.append(TextSegment(len(segments), start, end, box, line_id))
    except (TypeError, ValueError, IndexError):
        return None
    return segments if cursor == len(offsets) else None


def union(boxes):
    return (*[min(b[i] for b in boxes) for i in (0, 1)], *[max(b[i] for b in boxes) for i in (2, 3)])


def lines(segments):
    by_line = {}
    for i in segments:
        by_line.setdefault(i.line_id, []).append(i)
    return list(by_line.values())


def words(raw, line):
    return " ".join(raw[s.start:s.end] for s in line)


def footer_order(raw, segments, bottom=.90, gap_heights=2.5):
    groups = lines(segments)
    candidates = []
    for group in groups:
        text = words(raw, group)
        if re.fullmatch(r"Page\s+.{0,16}\d", text, re.I) and len(text.split()) <= 4:
            candidates.append(group)
    if len(candidates) != 1 or len(groups) < 3:
        return segments, "no_unique_page_marker"
    footer = candidates[0]
    body = [s for s in segments if s.line_id != footer[0].line_id]
    typical_height = median(s.box[3]-s.box[1] for s in body)
    if min(s.box[1] for s in footer) < bottom or (
        min(s.box[1] for s in footer)-max(s.box[3] for s in body) < gap_heights*typical_height
    ):
        return segments, "marker_not_isolated_below_body"
    order = body + footer
    return order, "moved_footer" if order != segments else "footer_already_last"


def build_view(raw, original, ordered, reason):
    ids = [segment.id for segment in ordered]
    if sorted(ids) != list(range(len(original))):
        raise ValueError("Correction did not preserve every segment exactly once")
    if ordered == original:
        return ReadingOrderView(raw, ids, reason, False)
    parts = []
    for index, segment in enumerate(ordered):
        if index:
            previous = ordered[index-1]
            parts.append(raw[previous.end:segment.start] if previous.id+1 == segment.id else " ")
        parts.append(raw[segment.start:segment.end])
    return ReadingOrderView("".join(parts), ids, reason, True)


def spatial_text(raw, tsv, width, height):
    segments = reconcile(raw, tsv, width, height) if tsv is not None else None
    if segments is None:
        reason = "geometry_unavailable" if tsv is None else "incomplete_reconciliation"
        return SpatialText((width, height), reason, [], build_view(raw, [], [], reason))
    return SpatialText((width, height), "complete", segments, build_view(raw, segments, *footer_order(raw, segments)))

