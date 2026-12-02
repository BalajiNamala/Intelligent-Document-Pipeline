"""Run a manifest-driven evaluation and publish the raw results and scores together."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from pypdfium2.version import PDFIUM_INFO
import pytesseract

from document_pipeline import process_document
from document_pipeline.ocr import DEFAULT_OCR_TIMEOUT, DEFAULT_PSM, SUPPORTED_PSM, validate_psm, validate_timeout
from .metrics import score_page, summarize


def environment():
    engine = shutil.which(pytesseract.pytesseract.tesseract_cmd)
    info = {"python": platform.python_version(), "os": platform.platform(), "cpu": platform.processor(),
            "packages": {p: version(p) for p in ("numpy", "opencv-python", "pillow", "pytesseract", "pypdfium2")},
            "pdfium": str(PDFIUM_INFO), "tesseract_executable": engine, "tesseract_version": None,
            "eng_traineddata_sha256": None}
    if engine:
        try:
            info["tesseract_version"] = subprocess.check_output([engine, "--version"], timeout=10).decode().splitlines()[0]
            langs = subprocess.check_output([engine, "--list-langs"], stderr=subprocess.STDOUT, timeout=10).decode()
            info["english_listed"] = "eng" in langs.splitlines()
            match = re.search(r'in "([^"]+)"', langs)
            if match:
                data = Path(match[1]) / "eng.traineddata"
                if data.is_file():
                    info["eng_traineddata_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
        except (OSError, subprocess.SubprocessError, UnicodeError, IndexError) as exc:
            info["probe_error"] = str(exc)
    return info


def check_engine(info):
    if not info["tesseract_executable"]:
        return "Tesseract executable could not be located"
    if info.get("probe_error"):
        return info["probe_error"]
    if not re.match(r"tesseract\s+v?5\.", info["tesseract_version"] or "", re.I):
        return "The frozen comparator requires Tesseract 5"
    if not info.get("english_listed"):
        return "Tesseract did not list the required eng language data"
    # Listing a traineddata file does not prove that the engine can load it.
    try:
        subprocess.run([info["tesseract_executable"], "stdin", "stdout", "-l", "eng", "--psm", "6"],
                       input=b"P5\n64 64\n255\n" + b"\xff" * 4096, capture_output=True,
                       check=True, timeout=10)
    except subprocess.CalledProcessError as exc:
        return f"English OCR probe failed: {exc.stderr.decode(errors='replace').strip()}"
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"English OCR probe failed: {exc}"
    return None


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def line(file, data):
    file.write(json.dumps(data, ensure_ascii=False) + "\n")


def group_scores(groups, labels, score):
    for dim, value in labels.items():
        groups[dim][value].append(score)
    groups["format_layout_profile"]["/".join(labels.values())].append(score)


def evaluate(manifest_path, destination, dpi, ocr_timeout=DEFAULT_OCR_TIMEOUT, psm=DEFAULT_PSM,
             footer_correction=False):
    validate_timeout(ocr_timeout)
    validate_psm(psm)
    manifest = load(manifest_path)
    root = manifest_path.parent
    env = environment()
    error = check_engine(env)
    header = dict(environment=env, render_dpi=dpi, ocr_config=f"--psm {psm}", psm=psm, ocr_timeout_s=ocr_timeout,
                  footer_correction=footer_correction,
                  manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  preflight={"status": "failed" if error else "passed",
                             "failure_kind": "dependency" if error else None, "error": error})
    if error:
        (destination / "report.json").write_text(json.dumps(header, indent=2), encoding="utf-8")
        return header
    groups = defaultdict(lambda: defaultdict(list))
    reading_order_groups = defaultdict(lambda: defaultdict(list))
    documents = defaultdict(list)
    with (destination / "raw.jsonl").open("w", encoding="utf-8", newline="\n") as raw, \
         (destination / "pages.jsonl").open("w", encoding="utf-8", newline="\n") as scores:
        for doc in manifest["documents"]:
            ref_path = root / doc["reference"]["path"]
            if hashlib.sha256(ref_path.read_bytes()).hexdigest() != doc["reference"]["sha256"]:
                raise ValueError(f"Reference hash mismatch: {ref_path}")
            ref = {p["page_id"]: p for p in load(ref_path)["pages"]}
            profiles = {v["page_ids"][0]: v["scan_profile"]["name"] for v in doc["variants"]
                        if v["input_format"] == "page_image"}
            for variant in doc["variants"]:
                fmt = variant["input_format"]
                result = process_document(root / variant["path"], render_dpi=dpi, ocr_timeout=ocr_timeout,
                                          psm=psm, footer_correction=footer_correction)
                if result.document_id and result.document_id != variant["sha256"]:
                    raise ValueError(f"Input hash mismatch: {variant['path']}")
                line(raw, {"source_id": doc["source_id"], "input_format": fmt, "result": asdict(result)})
                documents[fmt].append((result.status, result.latency_s))
                observed = {p.page_number: p for p in result.pages}
                page_ids = variant["page_ids"]
                for n in sorted(set(range(1, len(page_ids) + 1)) | observed.keys()):
                    pid = page_ids[n-1] if 1 <= n <= len(page_ids) else None
                    profile = "not_applicable" if fmt == "native_pdf" else profiles.get(pid, "unknown")
                    reference = ref[pid] if pid else None
                    page = observed.get(n)
                    row = score_page(reference, page)
                    labels = {"input_format": fmt, "layout": doc["layout_family"], "degradation": profile}
                    group_scores(groups, labels, row)
                    record = dict(row, **labels, source_id=doc["source_id"], page_id=pid, page_number=n)
                    if footer_correction:
                        view = page.spatial.reading_order if page and page.spatial else None
                        changed = bool(view and view.changed)
                        derived = score_page(reference, replace(page, raw_text=view.text)) if changed else row
                        reason = view.reason if view else "no_ocr_geometry"
                        record["reading_order"] = dict(derived, changed=changed, reason=reason)
                        group_scores(reading_order_groups, labels, record["reading_order"])
                    line(scores, record)
    report = {dim: {label: summarize(rows) for label, rows in values.items()} for dim, values in groups.items()}
    for fmt, docs in documents.items():
        report["input_format"][fmt].update(files=len(docs), total_document_s=sum(d[1] for d in docs),
                                           failed_documents=sum(d[0] == "failed" for d in docs))
    if footer_correction:
        report["reading_order"] = {
            dim: {label: dict(summarize(rows), changed_pages=sum(row["changed"] for row in rows))
                  for label, rows in values.items()}
            for dim, values in reading_order_groups.items()
        }
    report.update(header)
    (destination / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("evaluation/development/full/manifest.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render-dpi", type=int, default=144)
    parser.add_argument("--ocr-timeout", type=float, default=DEFAULT_OCR_TIMEOUT, metavar="SECONDS")
    parser.add_argument("--psm", type=int, choices=SUPPORTED_PSM, default=DEFAULT_PSM)
    parser.add_argument("--footer-correction", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output directory to preserve prior measurements")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out.parent) as stage:
        built = Path(stage) / "results"
        built.mkdir()
        report = evaluate(args.manifest, built, args.render_dpi, args.ocr_timeout, psm=args.psm,
                          footer_correction=args.footer_correction)
        built.rename(args.out)
    if report["preflight"]["error"]:
        print(json.dumps(report["preflight"], indent=2))
        return 2
    print(json.dumps(report["input_format"], indent=2))
    return int(any(group["failed"] or group["missing"] or group["extra"]
                   for group in report["input_format"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
