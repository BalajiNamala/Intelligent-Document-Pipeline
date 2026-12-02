# Synthetic development corpus

The [full development manifest](full/manifest.json) covers 16 fictional documents across 18 pages, with two templates per layout family and two content instances per template. The 67 files comprise 16 native PDFs, 16 scanned PDFs, 18 page PNGs, 16 references and one manifest. The two service notices have two pages each. Every other source has one page.

| Layout | Sources | Pages | Clean raster pages | Mild skew/blur raster pages | Sensitive occurrences |
|---|---:|---:|---:|---:|---:|
| Single-column prose | 4 | 6 | 3 | 3 | 30 |
| Labeled fields | 4 | 4 | 2 | 2 | 20 |
| Multi-column text | 4 | 4 | 2 | 2 | 20 |
| Tables with surrounding text | 4 | 4 | 2 | 2 | 44 |
| **Total** | **16** | **18** | **9** | **9** | **114** |

Each raster profile covers eight sources and 57 sensitive occurrences. A PNG and its matching scanned PDF page share a profile. Counts above use each underlying source page once. Each source has only one raster condition, so a direct performance comparison between profiles also reflects differences in content.

The four revised pilot sources are included in the full set with identical artifacts and hashes. To compare the [original pilot](pilot/manifest.json) with the [revised pilot](pilot-revised/manifest.json), match their internal source and page IDs. The owner reviewed the original five PNGs against their references and approved the revised approach.

| Source | Template | Raster condition | Detail to inspect |
|---|---|---|---|
| [dev-pro-01](pilot-revised/dev-pro-01/native.pdf) | Service notice | Clean grayscale | “Page 1 of 2” and “Page 2 of 2”, `09:15` and `1.25 m` |
| [dev-fld-01](pilot-revised/dev-fld-01/native.pdf) | Intake form | Mild skew and blur | `BF-007/B` appears in both the header and the identifier field |
| [dev-col-01](pilot-revised/dev-col-01/native.pdf) | Field bulletin | Mild skew and blur | Read all of “Morning survey” before “Return visit” |
| [dev-tab-01](pilot-revised/dev-tab-01/native.pdf) | Dispatch register | Clean grayscale | Check counts `2`, `12`, `3` in row order |

## Generate and inspect

Run these PowerShell commands from the repository root. The first command reports the local prerequisites. Generation uses the active Python interpreter, the CPU and fonts shipped with Matplotlib. The tested environment was Python 3.11.9 on Windows. Matplotlib draws text, embeds fonts and writes PDFs, Pillow creates the grayscale and lightly degraded images, and NumPy supplies the array backend. The tested versions are in [requirements.txt](requirements.txt).

```powershell
python -c "import sys, matplotlib, PIL, numpy; print(sys.version, matplotlib.__version__, PIL.__version__, numpy.__version__)"
python -B evaluation/development/generate.py --scope full
```

The full selection writes to `full/`. Without `--scope full`, the default is the four-source `pilot-revised/` selection. With existing output the generator rebuilds in a temporary directory and compares SHA-256 values for every file. A difference preserves the existing output. Use a fresh path to compare environments.

```powershell
python -B evaluation/development/generate.py --scope full --out evaluation/development/full-comparison
```

These commands open the revised field-form PDFs and PNG, then show the two annotated occurrences of the sample identifier.

```powershell
$form = 'evaluation/development/pilot-revised/dev-fld-01'
Invoke-Item "$form/native.pdf"
Invoke-Item "$form/scanned.pdf"
Invoke-Item "$form/dev-fld-01-p01.png"
$reference = Get-Content -Raw -Encoding UTF8 "$form/reference.json" | ConvertFrom-Json
$reference.pages[0].sensitive_tokens | Where-Object text -eq 'BF-007/B' | Format-Table block_id,cell_index,start,end,text
```

## Files and identity

```text
evaluation/development/
  .gitattributes        Stable line endings and binary file handling
  README.md
  requirements.txt      Tested Python package versions
  catalog.json          Source values, template assignments, pilot IDs and seed
  reference.py          Authored wording, cells, canonical reading order and tokens
  render.py             Native page layout, page rasterization and scan embedding
  generate.py           Selection, seeded scan profiles, output and manifest
  normalization.py      Pure function for evaluation copies of page text
  tests/                unittest suite and Windows PDF rendering helper
  pilot/                Original review snapshot, schema v1
  pilot-revised/        Four-source revised pilot snapshot, schema v2
  full/                 Complete development corpus, schema v2
    manifest.json
    <source_id>/
      reference.json
      native.pdf
      scanned.pdf
      <page_id>.png     One image per page
```

Each source has one UTF-8 JSON reference shared by all renditions. The reference and manifest distinguish the internal `source_id` from the fictional `visible_document_id` printed in the heading and used as the PDF title. Only page and total page numbers appear in the folio. Each reference page has an internal `page_id`, a one-based page number, canonical `text` and ordered `blocks`. Keep paths, filenames and internal identifiers out of future classifier inputs.

Each v2 `sensitive_tokens` entry identifies **one occurrence** of an authored identifier, date, time, quantity with unit, or table count. `occurrence_id` combines the page ID, block ID and starting offset. `start` is inclusive and `end` exclusive, counted in Unicode code points from the start of the raw block text. Thus `block["text"][start:end]` reproduces the literal. For a form or table row, `cell_index` is the zero-based index in the block's `cells` array. Each tab between cells counts as one character in block offsets. Administrative folio numbers participate in page text scoring but are excluded from sensitive-token annotations.

For example, the two `BF-007/B` entries point to `edition` and to `field_1`, cell 1. The count `12` points to `row_2`, cell 2 in the dispatch register. These anchors support inspection and future association tests. Initial OCR evaluation measures transcription. Any future occurrence score should align occurrences in page reading order and grant each recognized occurrence credit at most once. Correct field or row assignment requires a separate structured extraction metric.

The reference is assembled from fixed fictional values and authored template text **before rendering**. No OCR, PDF text extraction, or model prediction supplies the answers. A newline separates logical blocks. Visual line wrapping is omitted. The two columns read down the left column and then down the right. Form and table rows also carry a `cells` array, with a tab between cells in the canonical text. The page heading, date line and printed folio are included so the reference covers visible text.

Each manifest `documents` entry joins a source to its template, instance, ordered page IDs, reference path, and rendition paths. Each rendition declares its input format, media type, and page IDs in file order. Both PDFs contain the complete source. Each PNG maps to one page. All paths are relative to the manifest directory. SHA-256 digests cover the reference, each input file, and the source catalog. The revised manifest uses schema 2 and dataset version `dev-v2`, with the original `dev-v1` source catalog and seed.

**Reproducibility.** All pages are US Letter at 144 dpi (1,224 × 1,584 pixels). The native PDF contains embedded-font text. The PNG comes from the same page layout, and the scanned PDF embeds that PNG's pixels on a full page with no text layer. The catalog seed is `48127`. For each page the generator hashes the ASCII string `<seed>/<page_id>` with SHA-256, takes the first 16 hexadecimal digits as an integer and seeds a local Python random generator. The mild profile uses it to select a small signed rotation and applies a fixed 0.45-pixel Gaussian blur. The PNG manifest entry records the actual angle and blur used for both raster renditions. Clean pages receive neither operation. Packaged fonts and a fixed PDF creation date reduce machine and time variation. Other library builds or rendering environments may produce different byte hashes.

## Normalization for future OCR metrics

Keep the raw extracted page text and authored reference. Apply [normalize_for_ocr](normalization.py) symmetrically to separate evaluation copies of each page.

1. Apply Unicode NFC to give canonically equivalent character sequences the same representation.
2. Trim leading and trailing whitespace. Replace each internal run of Unicode whitespace, including tabs, repeated spaces and line endings, with one ASCII space.
3. For CER, compare the resulting Unicode code points including internal spaces. For WER, split the same string on whitespace. Punctuation remains attached to its word. An empty normalized string has zero words. Keep page boundaries and reading order.

For example, `BF-007/B\t\r\n-0.05   kg` normalizes to `BF-007/B -0.05 kg` (the backslash sequences here denote a tab and line ending). Signs, decimal points, leading zeroes, case, punctuation and the distinction between the minus sign and hyphen remain significant. A line break inside a word introduces a space. Printed hyphens are retained, including at line endings. The normalizer performs no spelling correction, number conversion or layout reordering. All occurrence offsets refer to raw reference blocks.

## Automated checks

```powershell
python -B -m unittest discover -s evaluation/development/tests -v
```

The suite checks the full inventory and file hashes, page counts inside the PDFs, reference text and occurrence spans, catalog values, table cells, and coverage of every non-folio digit. It verifies both templates in each layout, raster profile balance, normalization, pilot snapshot integrity, and equality of the revised pilot entries in the full manifest. It compares two fresh full builds in temporary directories. Running the full generation command above also compares a fresh build with the published corpus in the recorded environment.

Tests use Python's standard `unittest` and the existing rendering packages. A PDF text check uses `pdftotext` from PATH or its bundled Git for Windows location. A separate Windows check renders every scanned PDF page with the OS PDF reader and compares its grayscale pixels to the corresponding PNG. It compiles a small test helper in a temporary directory with the installed .NET Framework compiler. These two supplemental tests report a skip when their respective tools are unavailable.

## Manual review

Generated references carry `pending_manual_review`. The 12 sources added beyond the pilot have automated verification. Separate human review of those 13 pages is still outstanding. There is no independent human reviewer.

- [ ] Match the internal source, template and pages in the two manifests. Confirm the printed document code and “Page N of M” folio in all three formats.
- [ ] Read each rendered page against its canonical text, including the heading and footer. Check for extra, missing, clipped or overlapping text. Allow visual line wraps.
- [ ] Verify every sensitive token visually, especially decimal points, leading zeroes, signs, spaces before units, slashes, hyphens and dates.
- [ ] Check label/value associations, left-then-right column order, and table rows and columns. A correct number attached to the wrong row is an error.
- [ ] Select or search text in the native PDF. Inspect the scanned PDF and the PNG at the same zoom. A viewer with automatic OCR may offer text selection on its own.
- [ ] Record the source ID, page ID, variant, observed issue or approval, reviewer and date in review notes outside the generated directory. Keep generated references reproducible. Regenerate corrections into a fresh directory and review them before accepting a revision.

The corpus covers clean and lightly degraded printed English in a common visual style. Broader visual diversity and more severe degradation are deferred until an OCR baseline identifies specific weaknesses.
