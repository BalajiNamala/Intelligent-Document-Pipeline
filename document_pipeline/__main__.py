import argparse
from dataclasses import asdict
import json

from . import process_document
from .ocr import DEFAULT_OCR_TIMEOUT, DEFAULT_PSM, SUPPORTED_PSM


def main():
    parser = argparse.ArgumentParser(description="Extract raw text from images and PDFs as JSON Lines.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--render-dpi", type=int, default=144)
    parser.add_argument("--ocr-timeout", type=float, default=DEFAULT_OCR_TIMEOUT, metavar="SECONDS")
    parser.add_argument("--psm", type=int, choices=SUPPORTED_PSM, default=DEFAULT_PSM)
    parser.add_argument("--footer-correction", action="store_true", help="Include OCR geometry and a footer-corrected view")
    args = parser.parse_args()
    failed = False
    for path in args.paths:
        doc = process_document(path, render_dpi=args.render_dpi, ocr_timeout=args.ocr_timeout, psm=args.psm,
                               footer_correction=args.footer_correction)
        print(json.dumps(asdict(doc)))
        failed |= doc.status not in {"ok", "empty_text"}
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
