"""Isolated PSM 3 text/geometry experiment. Run with a fresh --out directory."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from document_pipeline import process_document
from document_pipeline.ocr import run_text_and_tsv
from document_pipeline.spatial import build_view, footer_order, reconcile
from .compare_psm import ROOT, digest
from .metrics import score_page, summarize
from .reading_order_geometry import column_order
from .run_baseline import check_engine, environment, line, load


BASE = Path("evaluation/runs/integrated-psm3-144dpi")
# Center values are the decision settings. The other settings are sensitivity probes.
FOOTER = {"default": (.90, 2.5), "relaxed": (.87, 2.), "strict": (.93, 3.),
          "position_only": (.93, 2.5), "gap_only": (.90, 3.)}
COLUMN = {"default": (2.5, 4), "relaxed": (2., 3), "strict": (3., 5),
          "width_only": (3., 4), "rows_only": (2.5, 5)}


def measured_candidate(path, baseline, engine):
    geometries = []

    def recognize(image, timeout, psm):
        text, tsv, width, height = run_text_and_tsv(image, timeout, psm, engine)
        # Reconcile and run both correction rules before the core page timer stops.
        details, segments = derive_default(text, tsv, width, height)
        geometries.append((details, segments))
        return text

    with patch("document_pipeline.ocr.recognize_bgr", recognize):
        result = process_document(path, render_dpi=baseline["render_dpi"],
                                  ocr_timeout=baseline["ocr_timeout_s"], psm=3)
    return result, geometries


def derive_default(raw, tsv, width, height):
    segments = reconcile(raw, tsv, width, height) if tsv is not None else None
    if segments is None:
        reason = "geometry_unavailable" if tsv is None else "incomplete_reconciliation"
        return dict(render_px=[width, height], reconciliation=reason, segments=[],
                    views={k: asdict(build_view(raw, [], [], reason)) for k in ("footer", "columns", "combined")}), None
    footer, fr = footer_order(raw, segments)
    columns, cr = column_order(raw, segments)
    combined, cfr = footer_order(raw, columns)
    return dict(render_px=[width, height], reconciliation="complete", segments=[asdict(s) for s in segments],
                views={"footer": asdict(build_view(raw, segments, footer, fr)),
                       "columns": asdict(build_view(raw, segments, columns, cr)),
                       "combined": asdict(build_view(raw, segments, combined, f"{cr}/{cfr}"))}), segments


def register(summary, pages, reference, row, details, segments):
    baseline = score_page(reference, row)
    output = {"control": baseline}
    if details is not None:
        for rule, view in details["views"].items():
            output[rule] = score_page(reference, replace(row, raw_text=view["text"]))
        if segments is not None:
            # This sweep is outside the timed path.
            for rule, fn, settings in (("footer", footer_order, FOOTER), ("columns", column_order, COLUMN)):
                details.setdefault("sensitivity", {})[rule] = {}
                for level, parameters in settings.items():
                    arranged, reason = fn(row.raw_text, segments, *parameters)
                    view = asdict(build_view(row.raw_text, segments, arranged, reason))
                    scored = score_page(reference, replace(row, raw_text=view["text"]))
                    details["sensitivity"][rule][level] = dict(
                        changed=view["changed"], reason=reason, word_edits=scored["word_edits"],
                        char_edits=scored["char_edits"], segment_ids=view["segment_ids"])
    for rule in ("footer", "columns", "combined"):
        output.setdefault(rule, baseline)
    for rule, scored in output.items():
        for layout in ("all", pages["layout"]):
            summary[pages["input_format"], rule, layout].append(scored)
    pages["variants"] = output
    if details is not None:
        pages["geometry"] = details
    pages["comparison"] = {
        rule: dict(word_delta=score["word_edits"]-baseline["word_edits"],
                   char_delta=score["char_edits"]-baseline["char_edits"],
                   lost_ordered_ids=sorted(set(baseline["matched_occurrences"])-set(score["matched_occurrences"])),
                   lost_literals=dict(Counter(baseline["literal_counts"])-Counter(score["literal_counts"])),
                   word_inventory_equal=Counter(baseline["normalized_output"].split()) ==
                                        Counter(score["normalized_output"].split()))
        for rule, score in output.items() if rule != "control"
    }


def run(output):
    manifest = ROOT / "manifest.json"
    baseline = load(BASE / "report.json")
    env = environment()
    if error := check_engine(env):
        raise ValueError(error)
    for key in ("tesseract_version", "eng_traineddata_sha256", "packages", "pdfium"):
        if env[key] != baseline["environment"][key]:
            raise ValueError(f"Baseline environment mismatch: {key}")
    if digest(manifest) != baseline["manifest_sha256"]:
        raise ValueError("Baseline manifest mismatch")
    saved = {}
    for entry in map(json.loads, (BASE / "raw.jsonl").read_text(encoding="utf-8").splitlines()):
        doc = entry["result"]
        key = entry["source_id"], entry["input_format"], Path(doc["source_file"]).name
        saved[key] = [(p["page_number"], p["status"], p["raw_text"]) for p in doc["pages"]]
    jobs = defaultdict(list)
    summary, times = defaultdict(list), defaultdict(list)
    png = {}
    anomalies = []
    sensitivity = defaultdict(Counter)
    for doc in load(manifest)["documents"]:
        reference = ROOT / doc["reference"]["path"]
        if digest(reference) != doc["reference"]["sha256"]:
            raise ValueError(f"Reference hash mismatch: {reference}")
        refs = {p["page_id"]: p for p in load(reference)["pages"]}
        for variant in doc["variants"]:
            if variant["input_format"] in ("page_image", "scanned_pdf"):
                jobs[variant["input_format"]].append((doc, variant, refs))
    with (output / "pages.jsonl").open("w", encoding="utf-8", newline="\n") as file:
        for fmt in ("page_image", "scanned_pdf"):
            batch = jobs[fmt]
            for repeat in range(2 if fmt == "page_image" else 1):
                for index, (doc, v, refs) in enumerate(batch):
                    path = ROOT / v["path"]
                    for kind in (("text", "both") if (index+repeat)%2 == 0 else ("both", "text")):
                        if kind == "both":
                            result, geometry = measured_candidate(path, baseline, env["tesseract_executable"])
                        else:
                            result = process_document(path, render_dpi=baseline["render_dpi"],
                                                      ocr_timeout=baseline["ocr_timeout_s"], psm=3)
                        times[fmt, kind, "document"].append(result.latency_s)
                        times[fmt, kind, "page"].extend(p.latency_s for p in result.pages)
                        if result.document_id != v["sha256"]:
                            raise ValueError(f"Input hash mismatch: {path}")
                        observed = [(p.page_number, p.status, p.raw_text) for p in result.pages]
                        if observed != saved[doc["source_id"], fmt, path.name]:
                            anomalies.append(dict(path=v["path"], kind=kind, repeat=repeat, status=result.status,
                                                  error=result.error, pages=[asdict(p) for p in result.pages]))
                        if kind == "text" or repeat:
                            continue
                        page_by_number = {p.page_number: p for p in result.pages}
                        available = iter(geometry)
                        for number, pid in enumerate(v["page_ids"], 1):
                            page = page_by_number.get(number)
                            details, segments = next(available, (None, None)) if page and page.status != "failed" else (None, None)
                            row = dict(page_id=pid, document_id=result.document_id, page_number=number,
                                       layout=doc["layout_family"], input_format=fmt, raw_text=page.raw_text if page else "",
                                       status=page.status if page else "missing", source_file=v["path"],
                                       page_metadata=page.metadata if page else None,
                                       failure_kind=page.failure_kind if page else "processing",
                                       error=page.error if page else result.error)
                            register(summary, row, refs[pid], page, details, segments)
                            if details:
                                identity = row["raw_text"], details["segments"], details["views"]
                                if fmt == "page_image":
                                    png[pid] = identity
                                elif png.get(pid) != identity:
                                    anomalies.append(dict(page_id=pid, kind="scanned_pdf_geometry_differs"))
                                if fmt == "page_image":
                                    for rule, settings in details.get("sensitivity", {}).items():
                                        default = settings["default"]
                                        for level, outcome in settings.items():
                                            counts = sensitivity[rule, level]
                                            counts["matched_pages"] += 1
                                            counts["applied"] += outcome["changed"]
                                            counts["flipped"] += outcome["segment_ids"] != default["segment_ids"]
                                            counts["multi_column_word_edits"] += (
                                                outcome["word_edits"] if row["layout"] == "multi_column_text" else 0)
                            line(file, row)
    report = dict(environment=env, render_dpi=baseline["render_dpi"], ocr_timeout_s=baseline["ocr_timeout_s"],
                  baseline_report_sha256=digest(BASE / "report.json"),
                  baseline_raw_sha256=digest(BASE / "raw.jsonl"), anomalies=anomalies,
                  scores={"/".join(key): summarize(rows) for key, rows in summary.items()},
                  timings={"/".join(key): dict(count=len(values), median_s=median(values), total_s=sum(values))
                           for key, values in times.items()},
                  sensitivity={"/".join(key): counts for key, counts in sensitivity.items()},
                  thresholds=dict(footer=FOOTER, columns=COLUMN))
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    output = parser.parse_args().out
    if output.exists():
        parser.error("Choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "experiment"
        staged.mkdir()
        run(staged)
        staged.rename(output)


if __name__ == "__main__":
    main()
