# PSM 3 reading-order experiment at 144 DPI

The footer rule fixed both known misplaced footers. The column rule abstained across the corpus. The combined result reduced multi-column word edits from 82 to 69 and missed the agreed target of 65 or fewer.

## Reproduce

```powershell
.\.venv\Scripts\python -B -m evaluation.compare_reading_order --out evaluation/runs/reading-order-repeat
```

The runner takes a fresh output path and uses the installed Tesseract, the development manifest and the saved integrated PSM 3 run. It verifies input hashes and engine settings, then compares its raw output to the saved run. It reuses application ingestion, rendering and page-level error handling. Only the OCR call inside the experiment is replaced, so a single timed subprocess writes both plain text and TSV. Timeouts and dependency failures use the existing failure categories.

## Data and rules

The correction receives only OCR text, Tesseract geometry and raster dimensions. Scoring joins references after the views are produced. Reconciliation compares the entire non-whitespace character sequence in emission order. Every segment points to a half-open character span in the original text and a rectangle expressed as fractions of the rendered page, measured from the top left. Adjacent TSV words with no raw-text separator share one segment and bounding rectangle when their line IDs agree. IDs are local to a page extraction. The output records the document hash, page number, dimensions and available PDF rotation metadata. An unreconciled page keeps the raw order.

The footer rule requires a unique, short English page marker in the bottom margin and a gap below all body segments. The column rule requires a sustained central gutter, similarly spaced body lines, and evidence of wrapped prose on both sides. Repeated large internal gaps and competing valid orders cause abstention. Reordering uses every segment exactly once. Original whitespace travels with segments that stay adjacent. Newly joined segments are separated by a space. A derived view preserves the original text byte-for-byte when it abstains. The raw view always preserves the engine output.

## Results per raster format

| View | Pages changed | Multi-column character edits | Multi-column word edits | Multi-column ordered sensitive matches |
|---|---:|---:|---:|---:|
| Raw PSM 3 | 0 | 356 | 82 | 17/20 |
| Footer only | 2 | 311 | 69 | 17/20 |
| Columns only | 0 | 356 | 82 | 17/20 |
| Combined | 2 | 311 | 69 | 17/20 |

Both field bulletins now put the footer after the right column. One is an exact normalized text match. The other still contains a misread header identifier and page marker. Both workshop digests still interleave their columns. They have a visible gutter, but the gap from the column heading to the body exceeds the allowed line spacing and their final line has only one word per side. Those are deliberately conservative exclusions in this experiment.

No page lost a previously credited ordered sensitive occurrence or exact sensitive literal, and every word inventory held. The 14 non-column pages had identical derived text and table rows retained their order. The changed pages each improved and the other two column pages held. Footer-only improved multi-column WER from 21.13% to 17.78%, a 15.9% reduction in word edits. Exact-sensitive counts and word coverage are transcription diagnostics and give no guarantees about table cell association.

## Threshold sensitivity

The footer location threshold ranged from 87% to 93% of page height and the required gap from two to three typical word heights. The column settings ranged from two to three typical character widths of gutter and three to five qualifying rows. Each rule was tested with jointly relaxed and strict settings as well as one-at-a-time stricter settings. None changed the output order on any of the 18 PNGs. Stable decisions on two templates give limited evidence about behavior on unrelated layouts. The small synthetic borderless-table and unrelated-panel fixtures exercise abstention, with one positive fixture for continuous two-column prose.

The PNG timing alternates text-only and dual-output processing order and reverses it on a second pass. The scanned PDFs run once each. Timings include ordinary ingestion and rendering, OCR process startup, both output files, reconciliation, and all three default views. The threshold sweep, scoring and artifact serialization are outside this measurement.

| Input | Text-only median per page | Experiment median per page | Overhead |
|---|---:|---:|---:|
| PNG, 36 timings per path | 357.91 ms | 377.37 ms | +5.44% |
| Scanned PDF, 18 timings per path | 423.15 ms | 448.69 ms | +6.03% |

All 36 page renditions reconciled fully. A single OCR process per page produced identical raw text to the saved PSM 3 run. PNG and PDF geometry and derived views matched on all paired pages. No failures or timeouts occurred. The experiment passed the +20% PNG latency limit. See the [run report](report.json) for page and document times, and [page-level results](pages.jsonl) for geometry, raw text, derived text, reasons and scores.
