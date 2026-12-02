"""Generate the reviewed-in-stages development corpus. Defaults to four pilots."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
from tempfile import TemporaryDirectory
import zlib

import matplotlib as mpl
from matplotlib import ft2font
import numpy as np
import PIL

from reference import BUILDERS, make_reference
from render import DPI, HEIGHT, WIDTH, write_variants


HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def planned_documents(catalog):
    """Check catalog identities and coverage without rendering future instances."""
    records = []
    template_ids = set()
    for spec in catalog["templates"]:
        if spec["template"] in template_ids or len(spec["instances"]) != 2:
            raise ValueError("Each distinct template needs two instances")
        template_ids.add(spec["template"])
        for instance, record in enumerate(spec["instances"], 1):
            records.append((spec, record, instance))
    by_layout = [s["layout"] for s in catalog["templates"]]
    if set(by_layout) != BUILDERS.keys() or any(by_layout.count(k) != 2 for k in BUILDERS):
        raise ValueError("Expected two templates for each of the four layouts")
    if len({r["id"] for _, r, _ in records}) != 16:
        raise ValueError("Expected 16 distinct source IDs")
    pilots = [s["layout"] for s, r, _ in records if r["id"] in catalog["pilot_ids"]]
    if len(catalog["pilot_ids"]) != 4 or sorted(pilots) != sorted(BUILDERS):
        raise ValueError("Expected one pilot per layout")
    return records


def scan_profile(seed, page_id, degraded):
    per_page = hashlib.sha256(f"{seed}/{page_id}".encode("ascii")).hexdigest()[:16]
    angle = random.Random(int(per_page, 16)).choice([-0.45, -0.30, 0.30, 0.45])
    return {"name": "mild_skew_blur" if degraded else "clean_grayscale",
            "rotation_degrees": angle if degraded else 0,
            "blur_radius_px": 0.45 if degraded else 0}


def artifact(directory, filename):
    path = directory / filename
    return {"path": f"{directory.name}/{filename}", "sha256": digest(path)}


def build(destination, scope):
    catalog_path = HERE / "catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    records = planned_documents(catalog)
    manifest = {
        "schema_version": 2, "dataset_version": "dev-v2",
        "source_catalog_version": catalog["dataset_version"],
        "split": "development", "selection": scope, "seed": catalog["seed"],
        "catalog_sha256": digest(catalog_path),
        "review_status": "pending_manual_review",
        "environment": {"python": platform.python_version(), "matplotlib": mpl.__version__,
                        "pillow": PIL.__version__, "numpy": np.__version__,
                        "freetype": ft2font.__freetype_version__, "zlib": zlib.ZLIB_RUNTIME_VERSION},
        "page_size_pt": [WIDTH, HEIGHT], "image_dpi": DPI, "documents": [],
    }
    for spec, record, instance in records:
        source_id = record["id"]
        if scope == "pilot" and source_id not in catalog["pilot_ids"]:
            continue
        directory = destination / source_id
        directory.mkdir()
        ref = make_reference(spec, record, instance)
        ids = [page["page_id"] for page in ref["pages"]]
        # Alternate scan conditions within each template. The pilot includes both.
        degraded = (instance == 1) == (spec["layout"] in {"labeled_fields", "multi_column_text"})
        profiles = [scan_profile(catalog["seed"], pid, degraded) for pid in ids]
        write_json(directory / "reference.json", ref)
        write_variants(directory, ref, profiles)
        variants = [
            {"input_format": fmt, "media_type": "application/pdf", "page_ids": ids,
             **artifact(directory, filename)}
            for fmt, filename in [("native_pdf", "native.pdf"), ("scanned_pdf", "scanned.pdf")]
        ]
        for pid, profile in zip(ids, profiles, strict=True):
            variants.append({"input_format": "page_image", "media_type": "image/png",
                             "page_ids": [pid], "scan_profile": profile,
                             **artifact(directory, f"{pid}.png")})
        manifest["documents"].append({
            "source_id": source_id, "visible_document_id": ref["visible_document_id"],
            "layout_family": spec["layout"], "template_id": spec["template"],
            "instance": instance, "page_ids": ids, "reference": artifact(directory, "reference.json"),
            "variants": variants,
        })
    write_json(destination / "manifest.json", manifest)


def files_with_hashes(root):
    return {p.relative_to(root): digest(p) for p in root.rglob("*") if p.is_file()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["pilot", "full"], default="pilot",
                        help="full selects all 16 development sources")
    parser.add_argument("--out", type=Path, help="output directory (defaults to pilot-revised/ or full/)")
    args = parser.parse_args()
    default_dir = "pilot-revised" if args.scope == "pilot" else "full"
    output = (args.out or HERE / default_dir).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not (output / "manifest.json").is_file():
        parser.exit(2, f"Choose a fresh output path. {output} already exists without a manifest.\n")
    # Stage the entire selection so a failed render cannot publish an incomplete dataset.
    with TemporaryDirectory(dir=output.parent, prefix=".dev-render-") as staging:
        built = Path(staging) / "generated"
        built.mkdir()
        with mpl.rc_context():
            mpl.rcdefaults()
            mpl.rcParams.update({"pdf.fonttype": 42, "text.usetex": False, "pdf.compression": 6})
            build(built, args.scope)
        if output.exists():
            if files_with_hashes(built) != files_with_hashes(output):
                parser.exit(2, f"Existing output differs. Use --out with a fresh path to compare: {output}\n")
            print(f"Verified identical {args.scope} files in {output}")
        else:
            built.rename(output)
            print(f"Generated {args.scope} files in {output}")


if __name__ == "__main__":
    main()
