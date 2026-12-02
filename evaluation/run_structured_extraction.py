"""Opt-in live evaluation on the small synthetic structured extraction fixtures."""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from document_pipeline import process_document
from document_pipeline.openai_provider import DEFAULT_MODEL, OpenAIProvider
from document_pipeline.results import DocumentResult, PageResult
from document_pipeline.structured_extraction import SCHEMA_DIR, extract_structured, load_schema
from .run_classification import render_page


CASES = Path(__file__).with_name("structured_cases.json")


def evaluate(cases, provider, *, ocr=False):
    results = []
    with TemporaryDirectory() if ocr else nullcontext() as directory:
        for case in cases:
            if ocr:
                path = Path(directory) / f"{case['id']}.png"
                render_page(path, case["text"])
                document = process_document(path)
            else:
                document = DocumentResult(case["id"], status="ok", pages=[PageResult(1, case["text"], status="ok")])
            schema = load_schema(SCHEMA_DIR / f"{case['schema']}.json")
            result = extract_structured(document, provider, schema)
            actual = {name: [value.status, value.value] for name, value in result.fields.items()}
            matches = {name: actual.get(name) == expected for name, expected in case["expected"].items()}
            results.append({"id": case["id"], "expected": case["expected"], "matches": matches, "result": asdict(result)})

    expected_count = sum(len(row["matches"]) for row in results)
    accepted = [(name, row) for row in results for name, value in row["result"]["fields"].items()
                if value["status"] == "found"]
    correct_accepted = sum(row["matches"][name] for name, row in accepted)
    expected_present = sum(expected[0] == "found" for row in results for expected in row["expected"].values())
    covered = sum(row["expected"][name][0] == "found" for name, row in accepted)
    return {
        "input": "png_ocr" if ocr else "reference_text",
        "expected_fields": expected_count,
        "matched_fields": sum(sum(row["matches"].values()) for row in results),
        "accepted_fields": len(accepted),
        "correct_accepted_fields": correct_accepted,
        "accepted_field_precision": correct_accepted / len(accepted) if accepted else None,
        "expected_present_fields": expected_present,
        "present_field_coverage": covered / expected_present if expected_present else None,
        "documents": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL)
    parser.add_argument("--ocr", action="store_true", help="Use OCR on rendered PNGs instead of reference text")
    args = parser.parse_args()
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        parser.error("Set OPENAI_API_KEY to run the live evaluation")
    report = evaluate(json.loads(CASES.read_text(encoding="utf-8")), OpenAIProvider(model=args.model), ocr=args.ocr)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return int(any(row["result"]["status"] not in {"ok", "needs_review"} for row in report["documents"]))


if __name__ == "__main__":
    raise SystemExit(main())
