"""Integrity checks for the full development corpus and its pilot snapshots."""

from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageChops, PdfParser

from evaluation.development.normalization import normalize_for_ocr
from evaluation.development.reference import sensitive_occurrences, text_block


HERE = Path(__file__).resolve().parents[1]
FULL = HERE / "full"
PILOT = HERE / "pilot-revised"
ORIGINAL = HERE / "pilot"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pdftotext_path():
    executable = shutil.which("pdftotext")
    if executable:
        return executable
    git = shutil.which("git")
    if git and sys.platform == "win32":
        bundled = Path(git).resolve().parents[1] / "mingw64" / "bin" / "pdftotext.exe"
        if bundled.is_file():
            return str(bundled)
    return None


class DevelopmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load(HERE / "catalog.json")
        cls.sources = {r["id"]: (r, spec, number) for spec in cls.catalog["templates"]
                       for number, r in enumerate(spec["instances"], 1)}
        cls.manifest = load(FULL / "manifest.json")
        cls.docs = cls.manifest["documents"]
        cls.refs = {d["source_id"]: load(FULL / d["reference"]["path"]) for d in cls.docs}
        cls.pilot = load(PILOT / "manifest.json")

    def test_manifest_and_file_integrity(self):
        for root, manifest, scope, expected in [
            (FULL, self.manifest, "full", self.sources.keys()),
            (PILOT, self.pilot, "pilot", self.catalog["pilot_ids"]),
        ]:
            with self.subTest(scope=scope):
                self.assertEqual((manifest["schema_version"], manifest["dataset_version"],
                                  manifest["split"], manifest["selection"]), (2, "dev-v2", "development", scope))
                self.assertEqual(manifest["catalog_sha256"], sha256(HERE / "catalog.json"))
                self.assertEqual(manifest["seed"], self.catalog["seed"])
                self.assertCountEqual([d["source_id"] for d in manifest["documents"]], expected)
                listed = ["manifest.json"]
                for doc in manifest["documents"]:
                    for entry in [doc["reference"], *doc["variants"]]:
                        path = root / entry["path"]
                        self.assertEqual(path.resolve().parent, root / doc["source_id"])
                        self.assertEqual(sha256(path), entry["sha256"], entry["path"])
                        listed.append(entry["path"])
                self.assertCountEqual(listed, [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()])

    def test_full_includes_exact_revised_pilot(self):
        full_docs = {doc["source_id"]: doc for doc in self.docs}
        for pilot_doc in self.pilot["documents"]:
            self.assertEqual(pilot_doc, full_docs[pilot_doc["source_id"]])

    def test_layout_template_and_scan_profile_balance(self):
        layouts = {"single_column_prose", "labeled_fields", "multi_column_text", "tables_with_text"}
        templates = {layout: set() for layout in layouts}
        profiles = {}
        for doc in self.docs:
            layout, template = doc["layout_family"], doc["template_id"]
            templates[layout].add(template)
            page_profiles = set()
            for variant in doc["variants"]:
                if variant["input_format"] != "page_image":
                    continue
                profile = variant["scan_profile"]
                name = profile["name"]
                page_profiles.add(name)
                if name == "clean_grayscale":
                    self.assertEqual((profile["rotation_degrees"], profile["blur_radius_px"]), (0, 0))
                else:
                    self.assertEqual(name, "mild_skew_blur")
                    self.assertIn(abs(profile["rotation_degrees"]), (0.30, 0.45))
                    self.assertEqual(profile["blur_radius_px"], 0.45)
            self.assertEqual(len(page_profiles), 1, doc["source_id"])
            profiles.setdefault((layout, template), []).append(page_profiles.pop())
        for layout in layouts:
            self.assertEqual(len(templates[layout]), 2)
            for template in templates[layout]:
                self.assertCountEqual(profiles[layout, template], ["clean_grayscale", "mild_skew_blur"])

    def test_original_pilot_integrity(self):
        original = ORIGINAL / "manifest.json"
        self.assertEqual(sha256(original), "680e808a06f95e93fa6ed99c449059f7f016df5bd45c3c191f79a87939d5ca88")
        for doc in load(original)["documents"]:
            for entry in [doc["reference"], *doc["variants"]]:
                self.assertEqual(sha256(ORIGINAL / entry["path"]), entry["sha256"], entry["path"])

    def test_page_accounting_in_files_and_metadata(self):
        for d in self.docs:
            ref = self.refs[d["source_id"]]
            page_count = 2 if d["template_id"] == "service_notice" else 1
            ids = [f"{d['source_id']}-p{i:02}" for i in range(1, page_count + 1)]
            self.assertEqual(d["page_ids"], ids)
            self.assertEqual([p["page_id"] for p in ref["pages"]], ids)
            self.assertEqual([p["page_number"] for p in ref["pages"]], list(range(1, len(ids)+1)))
            self.assertCountEqual([v["input_format"] for v in d["variants"]],
                                  ["native_pdf", "scanned_pdf"] + ["page_image"] * len(ids))
            image_ids = []
            for variant in d["variants"]:
                path = FULL / variant["path"]
                if variant["input_format"] == "page_image":
                    self.assertEqual(variant["page_ids"], [path.stem])
                    self.assertEqual(variant["media_type"], "image/png")
                    image_ids.append(path.stem)
                    with Image.open(path) as image:
                        self.assertEqual((image.format, image.size, image.mode), ("PNG", (1224, 1584), "L"))
                        image.verify()
                else:
                    self.assertEqual(variant["media_type"], "application/pdf")
                    self.assertEqual(variant["page_ids"], ids)
                    with path.open("rb") as handle, PdfParser.PdfParser(f=handle) as pdf:
                        self.assertEqual(len(pdf.pages), len(ids))
                        self.assertEqual(pdf.info[b"Title"].decode("ascii"), d["visible_document_id"])
            self.assertEqual(image_ids, ids)

    def test_references_and_neutral_folios(self):
        for doc in self.docs:
            ref = self.refs[doc["source_id"]]
            record, spec, instance = self.sources[doc["source_id"]]
            self.assertEqual(ref["schema_version"], 2)
            self.assertEqual(ref["split"], "development")
            self.assertEqual(ref["review_status"], "pending_manual_review")
            for key in ("source_id", "visible_document_id", "template_id", "layout_family", "instance"):
                self.assertEqual(ref[key], doc[key])
            self.assertEqual((ref["visible_document_id"], ref["template_id"], ref["layout_family"], ref["instance"]),
                             (record["code"], spec["template"], spec["layout"], instance))
            for page in ref["pages"]:
                blocks = page["blocks"]
                self.assertEqual(len(blocks), len({b["block_id"] for b in blocks}))
                self.assertEqual(page["text"], "\n".join(b["text"] for b in blocks))
                self.assertEqual(blocks[-1], {"block_id": "folio",
                                 "text": f"Page {page['page_number']} of {len(ref['pages'])}"})
                self.assertNotIn("dev-", page["text"])
                for b in blocks:
                    if "cells" in b:
                        self.assertEqual("\t".join(b["cells"]), b["text"])

    def test_only_footer_pixels_changed(self):
        for doc in self.pilot["documents"]:
            old_pages = load(ORIGINAL / doc["reference"]["path"])["pages"]
            for old_page, revised in zip(old_pages, self.refs[doc["source_id"]]["pages"], strict=True):
                self.assertEqual(old_page["blocks"][:-1], revised["blocks"][:-1])
                pid = revised["page_id"]
                path = Path(doc["source_id"]) / f"{pid}.png"
                with Image.open(ORIGINAL / path) as old, Image.open(PILOT / path) as new:
                    bounds = ImageChops.difference(old, new).getbbox()
                    self.assertIsNotNone(bounds, pid)
                    # Footer rule at 733 PDF points. Allow four points for scan rotation.
                    self.assertGreaterEqual(bounds[1], (733 - 4) * self.manifest["image_dpi"] / 72, pid)

    def test_occurrence_anchors(self):
        all_ids = set()
        for ref in self.refs.values():
            for page in ref["pages"]:
                blocks = {b["block_id"]: b for b in page["blocks"]}
                order = {key: i for i, key in enumerate(blocks)}
                positions = []
                for occ in page["sensitive_tokens"]:
                    block = blocks[occ["block_id"]]
                    start, end = occ["start"], occ["end"]
                    self.assertTrue(0 <= start < end <= len(block["text"]))
                    self.assertEqual(block["text"][start:end], occ["text"])
                    self.assertEqual(occ["occurrence_id"], f"{page['page_id']}/{occ['block_id']}/{start}")
                    self.assertNotIn(occ["occurrence_id"], all_ids)
                    all_ids.add(occ["occurrence_id"])
                    positions.append((order[occ["block_id"]], start))
                    if "cells" in block:
                        idx = occ["cell_index"]
                        self.assertTrue(0 <= idx < len(block["cells"]))
                        left = sum(len(c) + 1 for c in block["cells"][:idx])
                        self.assertTrue(left <= start < end <= left + len(block["cells"][idx]))
                    else:
                        self.assertNotIn("cell_index", occ)
                self.assertEqual(positions, sorted(positions))

    def test_sensitive_coverage_against_catalog_and_page_text(self):
        for source_id, ref in self.refs.items():
            record, _, _ = self.sources[source_id]
            expected = {(record["code"], "identifier"), (record["date"], "date")}
            for key, kind in [("amount", "quantity"), ("offset", "quantity"), ("time", "time")]:
                if key in record:
                    expected.add((record[key], kind))
            for parcel_id, _, count, mass in record.get("rows", []):
                expected.update([(parcel_id, "identifier"), (count, "count"), (mass, "quantity")])
            seen = set()
            for page in ref["pages"]:
                # Every digit in this authored corpus, except pagination, belongs to
                # exactly one sensitive occurrence. Check positions without using the generator's matcher.
                digits = [(b["block_id"], i) for b in page["blocks"] if b["block_id"] != "folio"
                          for i, char in enumerate(b["text"]) if char.isdecimal()]
                covered = []
                for token in page["sensitive_tokens"]:
                    seen.add((token["text"], token["kind"]))
                    covered.extend((token["block_id"], token["start"] + i)
                                   for i, char in enumerate(token["text"]) if char.isdecimal())
                self.assertEqual(covered, digits, page["page_id"])
            self.assertEqual(seen, expected, source_id)

    def test_pilot_sensitive_coverage_by_page(self):
        expected = {
            "dev-pro-01-p01": {"VW-041/A": 2, "2032-04-16": 2, "09:15": 1, "1.25 m": 1},
            "dev-pro-01-p02": {"VW-041/A": 2, "2032-04-16": 1, "1.25 m": 1},
            "dev-fld-01-p01": {"BF-007/B": 2, "2032-05-09": 1, "0.75 kg": 1, "-0.05 kg": 1},
            "dev-col-01-p01": {"LF-018/C": 2, "2032-03-18": 1, "08:40": 1, "2.50 m": 1},
            "dev-tab-01-p01": {"AQ-024/R": 1, "2032-07-24": 1, "BV-01/A": 1, "2": 1,
                               "0.45 kg": 1, "BV-10/B": 1, "12": 1, "0.05 kg": 1,
                               "BV-11/C": 1, "3": 1, "1.25 kg": 1},
        }
        for source_id in self.catalog["pilot_ids"]:
            for page in self.refs[source_id]["pages"]:
                self.assertEqual(Counter(t["text"] for t in page["sensitive_tokens"]), expected[page["page_id"]])

    def test_field_repetition_and_table_row_context(self):
        for source_id, ref in self.refs.items():
            record, spec, _ = self.sources[source_id]
            page = ref["pages"][0]
            tokens = page["sensitive_tokens"]
            if spec["layout"] == "labeled_fields":
                hits = [(t["block_id"], t.get("cell_index")) for t in tokens if t["text"] == record["code"]]
                self.assertEqual(hits, [("edition", None), ("field_1", 1)], source_id)
            if spec["layout"] == "tables_with_text":
                rows = {b["block_id"]: b["cells"] for b in page["blocks"] if "cells" in b}
                headings = rows["table_header"]
                labels = ("Parcel ID", "Contents", "Count", "Unit mass") if spec["template"] == "dispatch_register" else (
                    "Shelf tag", "Material", "On hand", "Unit mass")
                for n, values in enumerate(record["rows"], 1):
                    row_id = f"row_{n}"
                    self.assertEqual(dict(zip(headings, rows[row_id], strict=True)), dict(zip(labels, values, strict=True)))
                    annotations = {(t["cell_index"], t["text"]) for t in tokens if t["block_id"] == row_id}
                    self.assertEqual(annotations, {(headings.index(labels[i]), values[i]) for i in (0, 2, 3)})

    def test_repeats_in_one_block_and_embedded_digits(self):
        block = text_block("note", "2 and 2. Keep 12, 2.5, 0.2, ID-2/A, -2 and 02:12 separate.")
        hits = sensitive_occurrences("page", [block], {"2": "count"})
        self.assertEqual([(h["start"], h["end"]) for h in hits], [(0, 1), (6, 7)])

    def test_normalization_preserves_meaning_and_raw_text(self):
        raw = "\t Cafe\u0301\u00a0BF-007/B  \r\n-0.05 kg!\t"
        self.assertEqual(normalize_for_ocr(raw), "Café BF-007/B -0.05 kg!")
        self.assertTrue(raw.startswith("\t Cafe\u0301"))
        self.assertEqual(normalize_for_ocr(" \n\t"), "")
        for a, b in [("-0.05", "0.05"), ("−2", "-2"), ("1.20", "120"), ("01", "1"),
                     ("BF-007/B", "bf-007/b"), ("AB/4", "AB4"), ("kg.", "kg"),
                     ("part-\nnumber", "partnumber"), ("1kg", "1 kg")]:
            self.assertNotEqual(normalize_for_ocr(a), normalize_for_ocr(b))

    def test_deterministic_regeneration(self):
        with tempfile.TemporaryDirectory() as temporary:
            inventories = []
            for name in ("first", "second"):
                output = Path(temporary) / name
                subprocess.run([sys.executable, "-B", str(HERE / "generate.py"), "--scope", "full",
                                "--out", str(output)], check=True, stdout=subprocess.PIPE)
                inventories.append({p.relative_to(output): sha256(p) for p in output.rglob("*") if p.is_file()})
            self.assertEqual(len(inventories[0]), 67)
            self.assertEqual(inventories[0], inventories[1])

    def test_pdf_text_by_page(self):
        executable = pdftotext_path()
        if not executable:
            self.skipTest("pdftotext is unavailable")
        for doc in self.docs:
            pages = self.refs[doc["source_id"]]["pages"]
            for name in ("native", "scanned"):
                path = FULL / doc["source_id"] / f"{name}.pdf"
                raw = subprocess.check_output([executable, "-raw", "-enc", "UTF-8", str(path), "-"])
                actual = raw.decode("utf-8").split("\f")
                self.assertEqual(actual.pop().strip(), "")
                expected = [normalize_for_ocr(p["text"]) if name == "native" else "" for p in pages]
                self.assertEqual([normalize_for_ocr(p) for p in actual], expected)

    @unittest.skipUnless(sys.platform == "win32", "Windows PDF renderer required")
    def test_scanned_pdf_pixels(self):
        windows = Path(os.environ["SystemRoot"])
        framework = windows / "Microsoft.NET" / "Framework64" / "v4.0.30319"
        compiler = framework / "csc.exe"
        metadata = windows / "System32" / "WinMetadata"
        if not compiler.is_file() or not metadata.is_dir():
            self.skipTest("Windows .NET Framework compiler or WinRT metadata is unavailable")
        with tempfile.TemporaryDirectory() as temporary:
            executable = Path(temporary) / "RenderScan.exe"
            references = [framework / "System.Runtime.dll", framework / "System.Runtime.WindowsRuntime.dll"]
            references.extend(metadata / f"Windows.{name}.winmd" for name in ("Foundation", "Data", "Storage", "Graphics"))
            subprocess.run([str(compiler), "/nologo", f"/out:{executable}", *(f"/r:{p}" for p in references),
                            str(Path(__file__).with_name("RenderScan.cs"))], check=True)
            for doc in self.docs:
                output = Path(temporary) / doc["source_id"]
                output.mkdir()
                pdf = FULL / doc["source_id"] / "scanned.pdf"
                subprocess.run([str(executable), str(pdf), str(output), str(self.manifest["image_dpi"])],
                               check=True, timeout=60)
                for number, page_id in enumerate(doc["page_ids"], 1):
                    with Image.open(output / f"{number}.png") as raster, \
                         Image.open(FULL / doc["source_id"] / f"{page_id}.png") as source:
                        self.assertEqual(raster.size, source.size)
                        self.assertIsNone(ImageChops.difference(raster.convert("L"), source).getbbox(), page_id)
