"""Compare Tesseract segmentation modes using the frozen development corpus."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from document_pipeline import process_document
from .metrics import summarize, score_page
from .run_baseline import check_engine, environment, line, load


ROOT = Path("evaluation/development/full")
BASELINE = Path("evaluation/runs/tesseract5-144dpi")
MODES = (6, 3)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(output):
    manifest_path = ROOT / "manifest.json"
    baseline = load(BASELINE / "report.json")
    env = environment()
    if error := check_engine(env):
        raise SystemExit(error)
    for key in ("tesseract_version", "eng_traineddata_sha256", "packages", "pdfium"):
        if env[key] != baseline["environment"][key]:
            raise SystemExit(f"Frozen baseline environment differs on {key}")
    if digest(manifest_path) != baseline["manifest_sha256"]:
        raise SystemExit("Development manifest differs from the frozen baseline")
    saved = {}
    for entry in map(json.loads, (BASELINE / "raw.jsonl").read_text(encoding="utf-8").splitlines()):
        source = entry["source_id"]
        saved[source, entry["input_format"], Path(entry["result"]["source_file"]).name] = entry["result"]["pages"]

    jobs = defaultdict(list)
    for doc in load(manifest_path)["documents"]:
        ref_path = ROOT / doc["reference"]["path"]
        if digest(ref_path) != doc["reference"]["sha256"]:
            raise ValueError(f"Reference hash mismatch: {ref_path}")
        refs = {p["page_id"]: p for p in load(ref_path)["pages"]}
        for variant in doc["variants"]:
            fmt = variant["input_format"]
            if fmt in {"page_image", "scanned_pdf"}:
                jobs[fmt].append((doc, variant, refs))

    measured = defaultdict(list)
    groups = defaultdict(list)
    png_text = {}
    changes = []
    scan_differences = []
    with (output / "raw.jsonl").open("w", encoding="utf-8", newline="\n") as raw, \
         (output / "pages.jsonl").open("w", encoding="utf-8", newline="\n") as pages:
        for fmt in ("page_image", "scanned_pdf"):
            for repetition in range(1, 3 if fmt == "page_image" else 2):
                for index, (doc, variant, refs) in enumerate(jobs[fmt]):
                    path = ROOT / variant["path"]
                    source, layout = doc["source_id"], doc["layout_family"]
                    scores = {}
                    for mode in MODES if (index + repetition) % 2 else reversed(MODES):
                        result = process_document(path, render_dpi=baseline["render_dpi"],
                                                  ocr_timeout=baseline["ocr_timeout_s"], psm=mode)
                        if result.document_id != variant["sha256"]:
                            raise ValueError(f"Input hash mismatch: {path}")
                        line(raw, dict(mode=mode, input_format=fmt, repetition=repetition,
                                       source_id=source, result=asdict(result)))
                        observed = {p.page_number: p for p in result.pages}
                        expected_ids = variant["page_ids"]
                        if mode == 6:
                            actual = [(p.page_number, p.status, p.raw_text) for p in result.pages]
                            frozen = [(p["page_number"], p["status"], p["raw_text"]) for p in saved[source, fmt, path.name]]
                            if actual != frozen:
                                raise ValueError(f"PSM 6 raw parity failed: {path}")
                        if set(observed) - set(range(1, len(expected_ids) + 1)):
                            raise ValueError(f"Unexpected extra pages: {path}")
                        for number, pid in enumerate(expected_ids, 1):
                            page = observed.get(number)
                            current = score_page(refs[pid], page)
                            if fmt == "page_image" and current["latency_s"] is not None:
                                measured[mode].append(current["latency_s"])
                            if repetition == 2:
                                if png_text[mode, pid] != (current["status"], page.raw_text if page else ""):
                                    raise ValueError(f"OCR output differed between repeats: PSM {mode}, {pid}")
                                continue
                            key = current["status"], page.raw_text if page else ""
                            if fmt == "page_image":
                                png_text[mode, pid] = key
                            elif png_text[mode, pid] != key:
                                scan_differences.append(dict(mode=mode, page_id=pid))
                            scores[mode, pid] = current
                            for group in ("all", layout):
                                groups[fmt, mode, group].append(current)
                            line(pages, dict(current, mode=mode, input_format=fmt, page_id=pid, layout=layout))
                    if fmt == "page_image" and repetition == 1:
                        for pid in variant["page_ids"]:
                            before, after = (scores[m, pid] for m in MODES)
                            changes.append(dict(
                                page_id=pid, layout=layout,
                                word_edit_delta=after["word_edits"] - before["word_edits"],
                                character_edit_delta=after["char_edits"] - before["char_edits"],
                                lost_literals=dict(Counter(before["literal_counts"]) - Counter(after["literal_counts"])),
                                lost_ordered_ids=sorted(set(before["matched_occurrences"]) - set(after["matched_occurrences"])),
                                gained_ordered_ids=sorted(set(after["matched_occurrences"]) - set(before["matched_occurrences"])),
                            ))

    summaries = {}
    for (fmt, mode, group), rows in groups.items():
        summaries.setdefault(fmt, {}).setdefault(str(mode), {})[group] = summarize(rows)
    report = dict(environment=env, manifest_sha256=digest(manifest_path),
                  frozen_report_sha256=digest(BASELINE / "report.json"), frozen_raw_sha256=digest(BASELINE / "raw.jsonl"),
                  render_dpi=baseline["render_dpi"], ocr_timeout_s=baseline["ocr_timeout_s"],
                  png_timing_median_s={mode: median(samples) for mode, samples in measured.items()},
                  png_timing_samples={mode: len(samples) for mode, samples in measured.items()},
                  summaries=summaries, png_page_changes=changes, scanned_pdf_differences=scan_differences)
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new experiment output directory")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as work:
        output = Path(work) / "results"
        output.mkdir()
        compare(output)
        output.rename(args.out)


if __name__ == "__main__":
    main()
