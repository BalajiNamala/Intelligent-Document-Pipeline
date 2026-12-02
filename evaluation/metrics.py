"""Transcription scoring. Extraction has no dependency on this package."""

from collections import Counter
from difflib import SequenceMatcher
import re
from statistics import median

from .development.normalization import normalize_for_ocr


BEFORE_LITERAL = r"[\w.+/:−-]"
AFTER_LITERAL = r"[\w+/:−-]|\.\d"


def edit_distance(left, right):
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def matched_occurrences(page, expected, actual):
    # Equal subsequences are ordered and disjoint on *both* sides.
    aligned = SequenceMatcher(None, expected, actual, autojunk=False).get_matching_blocks()
    starts = {}
    offset = 0
    for block in page["blocks"]:
        starts[block["block_id"]] = offset
        offset += len(block["text"]) + 1
    hits = []
    for token in page["sensitive_tokens"]:
        raw_start = starts[token["block_id"]] + token["start"]
        prefix = page["text"][:raw_start]
        start = len(normalize_for_ocr(prefix))
        if start and prefix[-1:].isspace():
            start += 1
        literal = normalize_for_ocr(token["text"])
        if expected[start:start + len(literal)] != literal:
            raise ValueError(f"Invalid reference span: {token['occurrence_id']}")
        for a, b, size in aligned:
            if a <= start and start + len(literal) <= a + size:
                pos = b + start - a
                before, after = actual[max(0, pos - 1):pos], actual[pos + len(literal):]
                if not re.search(BEFORE_LITERAL + "$", before) and not re.match(AFTER_LITERAL, after):
                    hits.append(token["occurrence_id"])
                break
    return hits


def literal_candidates(actual, expected):
    if not expected:
        return []
    values = "|".join(re.escape(v) for v in sorted(expected, key=lambda v: (-len(v), v)))
    pattern = rf"(?<!{BEFORE_LITERAL})(?:{values})(?!{AFTER_LITERAL})"
    return re.findall(pattern, actual)


def literal_counts(actual, expected):
    return expected & Counter(literal_candidates(actual, expected))


def reference_literal_sequence(page):
    blocks = {b["block_id"]: (i, b["text"]) for i, b in enumerate(page["blocks"])}
    occurrences = []
    for token in page["sensitive_tokens"]:
        block_index, text = blocks[token["block_id"]]
        start, end = token["start"], token["end"]
        literal = normalize_for_ocr(token["text"])
        if not (0 <= start < end <= len(text)) or text[start:end] != token["text"] or not literal:
            raise ValueError(f"Invalid reference span: {token['occurrence_id']}")
        occurrences.append((block_index, start, -end, literal))
    return [literal for _, _, _, literal in sorted(occurrences)]


def longest_common_subsequence_length(left, right):
    if len(left) < len(right):
        left, right = right, left
    previous = [0] * (len(right) + 1)
    for value in left:
        current = [0]
        for j, candidate in enumerate(right, 1):
            if value == candidate:
                current.append(previous[j-1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def score_page(reference, result):
    expected = normalize_for_ocr(reference["text"]) if reference else ""
    status = result.status if result else "missing"
    actual = normalize_for_ocr(result.raw_text) if result and status != "failed" else ""
    words = expected.split()
    output_words = actual.split()
    expected_words, actual_words = Counter(words), Counter(output_words)
    literals = Counter(normalize_for_ocr(t["text"]) for t in reference["sensitive_tokens"]) if reference else Counter()
    candidates = literal_candidates(actual, literals)
    reference_order = reference_literal_sequence(reference) if literals else []
    whole_matches = longest_common_subsequence_length(reference_order, candidates)
    hits = matched_occurrences(reference, expected, actual) if reference and actual else []
    return {
        "normalized_reference": expected, "normalized_output": actual, "status": status,
        "method": result.method if result else None,
        "failure_kind": (result.failure_kind or "processing") if status == "failed" else
                        ("processing" if result is None else None),
        "expected": reference is not None, "returned": result is not None,
        "reference_chars": len(expected), "reference_words": len(words),
        "char_edits": edit_distance(expected, actual), "word_edits": edit_distance(words, output_words),
        "words_matched": sum((expected_words & actual_words).values()),
        "words_missing": sum((expected_words - actual_words).values()),
        "words_extra": sum((actual_words - expected_words).values()),
        "literal_counts": dict(literals & Counter(candidates)),
        "sensitive_expected": len(reference["sensitive_tokens"]) if reference else 0,
        "whole_value_ordered_matched": whole_matches,
        "whole_value_ordered_recall": ratio(whole_matches, len(reference_order)),
        "matched_occurrences": hits, "latency_s": result.latency_s if result else None,
    }


def ratio(n, d):
    return n / d if d else None


def quality(rows):
    totals = {key: sum(row[key] for row in rows) for key in
              ("expected", "returned", "char_edits", "word_edits", "reference_chars", "reference_words",
               "sensitive_expected", "words_matched", "words_missing", "words_extra", "whole_value_ordered_matched")}
    hits = sum(len(row["matched_occurrences"]) for row in rows)
    exact = sum(sum(row["literal_counts"].values()) for row in rows)
    return dict(totals, cer=ratio(totals["char_edits"], totals["reference_chars"]),
                wer=ratio(totals["word_edits"], totals["reference_words"]), sensitive_matched=hits,
                sensitive_recall=ratio(hits, totals["sensitive_expected"]),
                word_coverage=ratio(totals["words_matched"], totals["reference_words"]),
                exact_literals_matched=exact, exact_literal_recall=ratio(exact, totals["sensitive_expected"]),
                whole_value_ordered_recall=ratio(totals["whole_value_ordered_matched"], totals["sensitive_expected"]))


def summarize(rows):
    totals = quality(rows)
    completed_ocr = [r for r in rows if r["expected"] and r["method"] == "tesseract"
                     and r["status"] in {"ok", "empty_text"}]
    missing = sum(row["expected"] and not row["returned"] for row in rows)
    failed = sum(row["expected"] and row["status"] == "failed" for row in rows)
    latencies = [row["latency_s"] for row in rows if row["returned"]]
    return dict(totals, missing=missing, failed=failed, extra=sum(not r["expected"] for r in rows),
                partial=sum(r["status"] == "partial" for r in rows),
                empty_text=sum(r["status"] == "empty_text" for r in rows),
                failure_rate=ratio(failed + missing, totals["expected"]),
                failure_kinds={k: sum(r["failure_kind"] == k for r in rows)
                               for k in ("dependency", "processing", "timeout")},
                completed_ocr=dict(quality(completed_ocr),
                                   pages_with_text_errors=sum(r["char_edits"] > 0 for r in completed_ocr)),
                mean_page_s=ratio(sum(latencies), len(latencies)),
                median_page_s=median(latencies) if latencies else None)
