# Tesseract segmentation experiment at 144 DPI

PSM 3 met the agreed development thresholds. PSM 6 remains the application default. Review the [report](report.json), [page-level diagnostics](pages.jsonl), and [raw text and timings](raw.jsonl).

## Method

- Ran the 18 PNGs through both modes twice, serially. Alternated which mode ran first for each page and reversed that order for the second pass. Pooled 36 page timings per mode. Used one pass for accuracy and verified that raw output and statuses repeated exactly.
- Ran both modes once on the scanned PDF counterparts at 144 DPI. Raw text and statuses matched the paired PNGs on every page for both modes.
- Used the original image decoding, grayscale conversion, Tesseract 5.5.3, English language data, and 60-second timeout. Verified package and engine versions and input hashes. PSM 6 reproduced the frozen raw outputs exactly. The experiment overrides the segmentation argument only inside its runner.
- Kept CER, WER, and the existing order-sensitive sensitive-occurrence scorer. The additional word diagnostic counts exact normalized words per page and credits at most the expected multiplicity. The literal diagnostic uses whole-literal matching with the same boundary convention as the ordered scorer. It checks longer literals first, consumes each matching span once, and caps credit at the reference count on that page. These diagnostics measure transcription coverage. They cannot verify column, field, or cell association.

## Results

Both raster formats produced the same accuracy results. Each row below counts each source page once.

| Layout and page count | Character edits, 6 → 3 | Word edits, 6 → 3 | Word occurrences matched, 6 → 3 | Ordered sensitive matches, 6 → 3 | Exact sensitive literals, 6 → 3 |
|---|---:|---:|---:|---:|---:|
| Single-column prose (6) | 11 → 2 | 5 → 2 | 566 → 566 / 568 | 30 → 30 / 30 | 30 → 30 / 30 |
| Labeled fields (4) | 57 → 6 | 13 → 6 | 183 → 187 / 193 | 20 → 20 / 20 | 20 → 20 / 20 |
| Multi-column text (4) | 1,216 → 356 | 251 → 82 | 369 → 381 / 388 | 13 → 17 / 20 | 19 → 19 / 20 |
| Tables with surrounding text (4) | 83 → 7 | 19 → 7 | 253 → 263 / 270 | 43 → 43 / 44 | 43 → 43 / 44 |
| All 18 pages | 1,367 → 371 | 288 → 97 | 1,371 → 1,397 / 1,419 | 106 → 110 / 114 | 112 → 112 / 114 |

Overall CER fell from 16.26% to 4.41% and WER from 20.30% to 6.84%. Missing word occurrences fell from 48 to 22 and extra occurrences from 21 to 12. Median PNG page latency rose from 364.68 to 368.75 ms (+1.12%).

| Agreed gate | Result |
|---|---|
| At least 20% fewer multi-column word edits and improvement on at least three pages, with word coverage and exact-literal recall preserved | Passed. Word edits fell 67.3%, all four pages improved, coverage increased, and exact-literal recall held. |
| No increase in character or word edits by other layout. No newly dropped title, row, or previously recovered sensitive occurrence. | Passed on the corpus. No page had increased character or word edits. Manual comparison found no newly dropped title or table row. Every previously matched ordered ID retained credit. Every previously matched exact literal retained at least its prior count on that page. |
| All pages complete without new failures or timeouts, and median PNG latency rises by at most 20% | Passed. There were no failed or empty pages and no timeouts. |

### Remaining errors

- On both field bulletins, PSM 3 reads the left column before the right but puts the footer between them. On both workshop digests it still interleaves the columns. The latter pages improved mainly because their titles reappeared.
- PSM 3 recovered ten previously omitted titles across columns, forms, and tables. Ordered sensitive recall gained four matches, all on the field bulletins. Those values already appeared verbatim under PSM 6.
- Both modes misread the header occurrence of `MF-067/J` and table identifier `TL-51/J`. The header changed from `MF-067/]` to `MF-067/)`, while its separate body occurrence remained correct. `TL-51/J` remained `TL-51/)`.
- This experiment covers 18 pages from 16 synthetic development sources, including four multi-column pages across two templates. The paired PDFs confirm equivalence on this corpus and share the same raster pixels as the PNGs.

## Reproduce

```powershell
.\.venv\Scripts\python -B -m evaluation.compare_psm --out evaluation/runs/psm3-vs-psm6-repeat
```

Use a fresh output directory. Wall-clock timings depend on host load.
