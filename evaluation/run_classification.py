"""Evaluate the classifier on authored synthetic text or freshly rendered PNGs."""

import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from document_pipeline import process_document
from document_pipeline.classification import classify_document, load_rules
from document_pipeline.results import DocumentResult, PageResult


CASES = Path(__file__).with_name("classification_cases.json")


def render_page(path, text):
    page = Image.new("RGB", (1100, 510), "white")
    font = ImageFont.load_default(size=32)
    ImageDraw.Draw(page).multiline_text((55, 55), text, fill="black", font=font, spacing=14)
    page.save(path)


def evaluate(cases, rules, *, ocr=False):
    predictions = []
    with TemporaryDirectory() if ocr else nullcontext() as directory:
        for index, case in enumerate(cases, 1):
            if ocr:
                path = Path(directory) / f"sample-{index:02}.png"
                render_page(path, case["text"])
                document = process_document(path)
            else:
                status = "ok" if case["text"].strip() else "empty_text"
                document = DocumentResult(source_file="", status=status,
                                          pages=[PageResult(1, case["text"], status=status)])
            result = classify_document(document, rules)
            predictions.append(dict(id=case["id"], case=case["case"], expected=case["label"],
                                    expected_reason=case["reason"], predicted=result.label,
                                    reason=result.reason, extraction_status=document.status))

    labels = sorted({p["expected"] for p in predictions} | {p["predicted"] for p in predictions})
    confusion = Counter((p["expected"], p["predicted"]) for p in predictions)
    supported = [p for p in predictions if p["case"] == "supported"]
    unsupported = [p for p in predictions if p["case"] == "unsupported"]
    unknown = [p for p in predictions if p["expected"] == "unknown"]

    def rate(n, d):
        return n / d if d else None

    return {
        "input": "png_ocr" if ocr else "reference_text",
        "documents": len(predictions),
        "label_accuracy": rate(sum(p["predicted"] == p["expected"] for p in predictions), len(predictions)),
        "reason_accuracy": rate(sum(p["reason"] == p["expected_reason"] for p in predictions), len(predictions)),
        "supported_coverage": rate(sum(p["predicted"] != "unknown" for p in supported), len(supported)),
        "unsupported_false_accept_rate": rate(sum(p["predicted"] != "unknown" for p in unsupported), len(unsupported)),
        "expected_unknown_false_accept_rate": rate(sum(p["predicted"] != "unknown" for p in unknown), len(unknown)),
        "extraction_issues": sum(p["extraction_status"] not in {"ok", "empty_text"} for p in predictions),
        "per_class": {
            label: {
                "support": sum(confusion[label, p] for p in labels),
                "precision": rate(confusion[label, label], sum(confusion[t, label] for t in labels)),
                "recall": rate(confusion[label, label], sum(confusion[label, p] for p in labels)),
            }
            for label in labels
        },
        "confusion": {t: {p: confusion[t, p] for p in labels} for t in labels},
        "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr", action="store_true", help="Render each fixture and run the extractor before classifying")
    parser.add_argument("--rules", type=Path, help="Use a custom classifier rules JSON file")
    args = parser.parse_args()
    report = evaluate(json.loads(CASES.read_text(encoding="utf-8")),
                      load_rules(args.rules) if args.rules else load_rules(), ocr=args.ocr)
    print(json.dumps(report, indent=2))
    return int(bool(report["extraction_issues"]))


if __name__ == "__main__":
    raise SystemExit(main())
