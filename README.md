# Intelligent Document Pipeline

The Python interface accepts a path to a PNG, JPEG or PDF. It returns a document record with a SHA-256 content ID, source path, metadata, status, elapsed time and ordered page results. Each page carries its one-based number, raw text, extraction method, status, warnings, error details and elapsed time.

## Set up and run

Use Python 3.11 and Tesseract 5 with English language data. Install the native executable using the [Tesseract installation guide](https://tesseract-ocr.github.io/tessdoc/Installation.html). On Windows, the 5.5.3 installer may request administrator approval. Put the executable on PATH or set `TESSERACT_CMD` to its absolute path before starting Python. The default Program Files and per-user Programs locations are also checked on Windows.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m document_pipeline evaluation/development/full/dev-pro-01/native.pdf
.\.venv\Scripts\python -m document_pipeline --render-dpi 144 evaluation/development/full/dev-pro-01/scanned.pdf
.\.venv\Scripts\python -m document_pipeline --footer-correction evaluation/development/full/dev-col-01/scanned.pdf
.\.venv\Scripts\python -m unittest discover -s tests -v
.\.venv\Scripts\python -m evaluation.run_baseline --out evaluation/runs/my-psm3-run
.\.venv\Scripts\python -m evaluation.run_baseline --psm 6 --out evaluation/runs/my-psm6-run
.\.venv\Scripts\python -m evaluation.run_baseline --footer-correction --out evaluation/runs/my-footer-run
```

On Linux and macOS, use `.venv/bin/python` for the same module commands. The command-line extractor emits one JSON document per input path and continues after errors. It exits with status 1 if any document fails or has partial extraction.

```python
from document_pipeline import process_document

document = process_document("incoming/correspondence.pdf", render_dpi=144)
for page in document.pages:
    print(page.page_number, page.method, page.status, repr(page.raw_text))
```

## Streamlit demo

From the repository root, use the project's Python 3.11 environment to install the optional UI dependencies and launch the app. For OCR, install Tesseract with English language data as described above.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-ui.txt
.\.venv\Scripts\python -m streamlit run streamlit_app.py --server.address 127.0.0.1
```

On Linux and macOS, replace `.\.venv\Scripts\python` with `.venv/bin/python`. Open [the local app](http://localhost:8501).

1. Upload a PDF, PNG or JPEG up to 25 MB and select **Process document**. For a quick local demo, use `evaluation/development/full/dev-pro-01/native.pdf`.
2. Browse the **Pages** tab for raw text, page status, method and latency. Expand **Classification details** for the decision and page evidence. The optional OCR footer correction exposes a separate reading-order view.
3. For the optional API features, set `OPENAI_API_KEY` in the environment before launch. **Extract fields** and **Generate summary** each explicitly send extracted page text to OpenAI. Use an authorized document for those actions. The fields tab supports automatic schema selection and manual selection of invoice or business correspondence. The summary tab shows verified excerpts and flags incomplete source text.
4. Select **Download results JSON** to export the page records, classification, and any structured or summary results you have run. The export includes available usage and timing and may contain sensitive document text.

The source coverage message applies across the result tabs. The JSON export includes the same message and page lists under `source_coverage`. A page with no recovered text may be blank or unreadable. Partial extraction and explicit processing failures are reported separately. The existing extraction and summarization rules still decide which pages each action can use. An interrupted OpenAI response is reported as a provider error, and you can still inspect and download the local results.

The demo keeps results for one active upload in the browser session. Uploading a different file or changing the footer option clears the current results. Changing the schema clears structured fields from the view and export. Select **Extract fields** to run the new schema. The optional API features use `gpt-6-luna` by default. Set `OPENAI_MODEL` to override it with a supported model.

## Optional footer correction and spatial data

Set `footer_correction=True` in `process_document` or pass `--footer-correction` on either CLI. OCR pages then get a `spatial` object from the same Tesseract invocation as `raw_text`. The default OCR mode is PSM 3. Native PDF text continues to use the native reader.

- `spatial.segments` contains page-local IDs, half-open character offsets into the exact `raw_text`, normalized rectangles in visible raster coordinates, and Tesseract line IDs. Rectangles are `(left, top, right, bottom)` with a top-left origin. Use the document SHA-256 and page number to identify the source and the recorded raster dimensions to recover pixel coordinates.
- `spatial.reading_order` contains a derived `text`, ordered `segment_ids`, a `changed` flag and a decision `reason`. The rule moves a short, isolated English page marker below the body to the end. If geometry is unavailable or cannot be reconciled completely, the derived view returns the original text and records the reason. OCR without the option and native PDF extraction return `spatial: null`.
- With the option enabled, the evaluator continues to score raw text at the top level and adds a `reading_order` section for the derived view. Page records include the decision and both scores. The column rule is available through the [isolated experiment](evaluation/runs/reading-order-144dpi/README.md).

## Processing behavior

- [Document ingestion](document_pipeline/__init__.py) handles file identity, supported formats, metadata and document outcomes. [Page and document records](document_pipeline/results.py) use Python dataclasses. Application calls accept arbitrary supported paths independently of the development corpus.
- Image OCR uses OpenCV color decoding, BGR-to-grayscale conversion and Pillow before invoking Tesseract. PSM 3 is the default. Use `psm=6` in `process_document` or `--psm 6` on either CLI to reproduce the original single-block comparator. These are the two supported modes. English is Tesseract's default, and raw output retains whitespace. [Image OCR](document_pipeline/ocr.py)
- [PDF processing](document_pipeline/pdf.py) owns all PDFium extraction and rendering calls. It processes one page at a time with serialized access to PDFium. Usable native text is returned in backend order. Pages without non-whitespace native text are rendered at the requested DPI and passed to the same OCR function. The default is 144 DPI. Renders over 50 million pixels produce a page failure to bound bitmap allocations.
- A page with native text and detected image objects returns the native text and a `partial` status. The image may contain a logo or a scanned table. Region recognition, reading-order reconstruction and validation of existing hidden text layers are future work. Image-object inspection uses PDFium's object traversal and nesting limit. Text extraction success alone cannot establish semantic completeness.
- A native extraction exception is retained as a warning during OCR fallback. Page errors retain their page number and processing continues. Empty OCR output has status `empty_text`. Blank-looking pages can also contain unrecognized text. Missing files, unsupported extensions, empty files, zero-page documents and processing failures have explicit document outcomes.

## Document classification

Classification is a separate call over an existing extraction result. The default categories are `invoice`, `business_correspondence`, and `unknown`.

```python
from document_pipeline import process_document
from document_pipeline.classification import classify_document, load_rules

document = process_document("incoming/letter.pdf")
result = classify_document(document)
print(result.label, result.reason)
for evidence in result.evidence:
    print(evidence.label, evidence.page_number, evidence.cue_id, repr(evidence.text))

# Supply a different rule set when needed.
# result = classify_document(document, load_rules("custom-rules.json"))
```

The [default rules](document_pipeline/classification_rules.json) use case-insensitive regular expressions, cue weights and required evidence groups. A cue scores at most once per document. A category qualifies after meeting its score threshold and required groups. If two qualifying categories fall within the configured score margin, the classifier returns `unknown` with reason `ambiguous`. Other abstention reasons are `insufficient_text` when no complete page has usable text and `no_supported_match` when no category qualifies. Scores describe matched evidence and are uncalibrated. Evidence includes the category, cue ID, one-based page number, exact snippet, and half-open Python character offsets into that page's `raw_text`.

The classifier uses raw text from pages with status `ok`. A document with other failed or partial pages may still be classified from its complete pages. Rules depend on recognizable English phrases. OCR errors, unusual invoice layouts, or informal correspondence can cause abstention. Rules never read file paths or evaluation labels.

The [synthetic classification cases](evaluation/classification_cases.json) cover supported categories, unsupported lookalikes, ambiguous documents, and empty input. The default command evaluates authored text. The OCR command renders temporary PNGs from those same cases and classifies their extraction results. The runner reports per-class precision and recall, accepted coverage on supported cases, false accepts on unsupported cases, and extraction issues. These fixtures exercise expected behavior and provide no estimate of accuracy on unseen document families.

```powershell
.\.venv\Scripts\python -B -m evaluation.run_classification
.\.venv\Scripts\python -B -m evaluation.run_classification --ocr
```

## Structured extraction demo

The optional extractor accepts the existing `DocumentResult` and a provider. By default, it uses the classifier to select the invoice or business correspondence schema. Provide an explicit schema to extract from a document whose type is already known. The extraction API and CLI retain their existing behavior.

```python
from document_pipeline import process_document
from document_pipeline.openai_provider import OpenAIProvider
from document_pipeline.structured_extraction import extract_structured, load_schema

document = process_document("incoming/invoice.pdf")
result = extract_structured(document, OpenAIProvider())
print(result.status, result.required_unresolved, result.usage, result.latency_s)

# Supply a schema explicitly when the document type is known.
# schema = load_schema("document_pipeline/structured_schemas/invoice.json")
# result = extract_structured(document, OpenAIProvider(model="gpt-6-luna"), schema)
```

The [invoice schema](document_pipeline/structured_schemas/invoice.json) and [correspondence schema](document_pipeline/structured_schemas/business_correspondence.json) declare field types, required fields, and regular expressions for the text surrounding a value. The generic engine sends the field list as a strict response schema. It validates the returned object locally, then resolves each verbatim quote against the stated page and checks that the surrounding source text supports that field. Accepted evidence includes the source document hash when available, the page number, the quote, and half-open offsets into the page's `raw_text`.

Every field reports `found`, `missing`, `ambiguous`, or `unverified`. An unresolved field has a null accepted value. Verified alternatives remain visible for review. A missing required field or any ambiguous or unverified field makes the result `needs_review`. Automatic schema selection abstains on unknown types. Empty or incomplete sources and sources over 24,000 characters stop before the API call. Provider errors and malformed responses have separate outcomes.

The invoice total opts into an independent local conflict check. It scans the extracted pages for complete decimal values on lines that match the existing total prefix and suffix. If it finds numerically distinct values, it returns `ambiguous` with exact quotes and offsets even when the provider returned only one value or an empty list. A single source value never fills a field or turns rejected evidence into an accepted value. Repeated spellings such as `52.0` and `52.00` count as one amount.

The [OpenAI adapter](document_pipeline/openai_provider.py) reads `OPENAI_API_KEY` when called, defaults to `gpt-6-luna`, and uses one text-only Responses API request with strict structured output, a 60-second timeout, and a 2,500-token output cap. It records the returned model and input, output, and total tokens when available. Result timing includes provider-call latency and total structured-extraction latency. No SDK or other dependency is required.

The demo expects English labeled fields. The sender rule allows blank lines between a recognized sign-off and the name. The quote must still reproduce those line breaks and any blank-line whitespace exactly. Amounts use decimal-point notation and optional comma grouping. Ambiguous slash dates remain unresolved, and a currency symbol alone cannot establish a currency code.

The conflict scan covers same-line labeled amounts and compares numeric values. It can miss totals with damaged labels, multiline layouts, or equal amounts in different currencies. It can flag totals from an attachment that happens to use the same label. Other fields still depend on the provider to surface competing candidates. Source quotes ground results in the extracted text, where OCR errors may persist.

### Live API evaluation

Set `OPENAI_API_KEY` in the current shell. The commands below make billed requests for four synthetic cases each. Start with reference text to test candidate extraction, then use the optional OCR pass to measure the combined workflow. The harness supplies the labeled schema to isolate structured extraction from classification.

```powershell
.\.venv\Scripts\python -B -m evaluation.run_structured_extraction --model gpt-6-luna
.\.venv\Scripts\python -B -m evaluation.run_structured_extraction --model gpt-6-luna --ocr
```

The evaluation prints per-field outcomes, available token usage and latency, accepted-field precision, and coverage of fields expected to have a value. Set `OPENAI_MODEL` or pass `--model` to select another Responses model that supports strict structured outputs. The local tests use fake providers and mocked HTTP responses, so they require no key.

## Document summarization

Summarization is a separate optional call over `DocumentResult`. The OpenAI adapter uses the same `OPENAI_API_KEY` setup as structured extraction. Its default model is GPT-6 Luna. A call with usable input sends the available extracted text in one request.

```python
from document_pipeline import process_document
from document_pipeline.summarization import summarize_document

summary = summarize_document(process_document("incoming/letter.pdf"))
if summary.source_incomplete:
    print("Summary is based on incomplete source text.", summary.incomplete_pages)
print(summary.status, summary.reason)
for heading, excerpts in (("Overview", summary.overview), ("Key points", summary.key_points)):
    print(heading)
    for excerpt in excerpts:
        print(f"Page {excerpt.page_number}: {excerpt.text}")
```

There are up to two overview excerpts and five key points. Each excerpt must match complete lines at a unique location on its stated page. The result includes half-open character offsets into that page's `raw_text`. The summary uses source wording and the verifier rejects invented text and clipped lines. It can still miss important context, especially across line breaks, and it inherits OCR errors from the source text.

The summarizer can use available text from a partial page. It skips failed and textless pages and reports them in `incomplete_pages`. A summary based on incomplete source has `source_incomplete=True`. If any excerpts pass validation, its status is `partial`. The result also records rejected excerpt counts, token usage and latency when available. Empty sources and inputs above the demo's 24,000-character text limit return without making a provider call. To change the model, pass `OpenAIProvider(model="your-model")` as the second argument. Local tests use a fake provider or mocked HTTP.

## Development evaluation

The [evaluation runner](evaluation/run_baseline.py) joins application results to the manifest **after extraction**. Its default evaluation covers 50 files and 54 expected page renditions. PNG and scanned PDF measurements refer to the same 18 underlying page images. Each run publishes into a fresh directory.

| File | Contents |
|---|---|
| `raw.jsonl` | Full application output and source identifier for every input, including failures |
| `pages.jsonl` | Normalized reference and output copies, page ID, counts and matched sensitive occurrence IDs |
| `report.json` | Pooled scores and timing by input format, layout, raster degradation and their combination, plus environment and manifest fingerprint |

The [scorer](evaluation/metrics.py) uses the existing [page normalization policy](evaluation/development/normalization.py). It applies Unicode NFC and collapses runs of whitespace. Case, signs, punctuation and leading zeroes remain significant.

- **CER and WER** divide summed Levenshtein edits by summed reference code points or whitespace-delimited words respectively. Each internal space counts for CER. Missing or failed pages incur reference-length deletions. Blank references and extra pages contribute insertions for any output. A zero pooled denominator gives JSON `null`.
- **Sensitive occurrence recall** divides matched reference occurrences by expected occurrences. Python's deterministic `SequenceMatcher`, with its popular-character heuristic disabled, aligns normalized page characters in reading order. Credit requires the entire literal in one matching subsequence, with token boundaries checked so a count like `2` cannot match inside `12` or `2.5`. Disjoint matches prevent reuse. This is a conservative transcription measure. Reordering can lower recall, and multiple identical nearby strings may have ambiguous alignment. Field and cell association need separate metrics.
- **Word coverage** divides exact matched word occurrences by reference words. Each page credits the smaller of the reference and output counts for each normalized word. Missing and extra counts record the remaining occurrences. **Exact-literal recall** uses the same normalization and literal boundaries as ordered recall. It matches whole literals, gives longer literals priority at the same position, and caps credit at the expected count per page. These diagnostics ignore order and cannot verify field or cell association. Page scores include the word counts and matched counts by literal. Grouped reports include both rates and their denominators.
- **Whole-value ordered recall** is a supplementary diagnostic added after reviewing the holdout results. It aligns exact literals in page order and leaves the original character-aligned recall as a separate measure. Reference occurrences are ordered by block and character offset. The scorer takes the longest common subsequence of those values and the untruncated, nonoverlapping OCR candidates used for exact-literal recall. Each occurrence can match once. `whole_value_ordered_matched` is the count and `whole_value_ordered_recall` divides it by `sensitive_expected`. Groups pool page counts, including zero matches for failed or missing pages. If there are no expected occurrences, recall is `null`. Both fields appear in page and group scores, including the footer-corrected `reading_order` view.
- **Page failure rate** divides missing plus explicitly failed expected pages by all expected pages. Partial and empty-text pages are counted separately and scored using the available text. A document-level open failure results in missing expected pages. An unexpected extra page is reported separately. The evaluator preserves the report and returns exit status 1 on missing, failed or extra pages.
- **Latency** is elapsed wall-clock time. Page mean and median include returned failures and exclude missing pages. Per-format document totals include file hashing, validation, PDF opening and page work. Evaluation, reference loading, serialization and interpreter startup are outside the timed document call. Timings depend on the host and cache state. Native PDFs use the degradation label `not_applicable`.

Whole-value ordered matches are bounded by exact-literal matches. The gap reflects order under the shared literal matching rules. The new score can help investigate character-alignment artifacts, but repeated identical values may allow several equally good alignments and a value in the wrong cell can still earn credit. Overlapping literals follow the same longest-match policy as exact-literal recall. The diagnostic does not use table cells, OCR boxes, or numeric tolerances, and it reports aggregate match counts without choosing a particular alignment. Per page, its count-only algorithm takes O(n × m) time and O(min(n, m)) working memory for n annotated occurrences and m OCR candidates. The diagnostic was validated on development data. Published historical scores retain their original definitions and values.

The [development corpus guide](evaluation/development/README.md) documents data provenance and review status. The independent `pdftotext` and Windows renderer checks remain in the dataset test suite. The pipeline uses the portable PDFium wheel. When redistributing binaries, include the PDFium and bundled third-party notices supplied with that wheel. See the [backend licensing guide](https://pypdfium2.readthedocs.io/en/stable/readme.html#licensing).

### Initial Windows run at 144 DPI

The [initial report](evaluation/runs/initial-144dpi/report.json) records 18 successful native pages, zero character and word edits across 8,408 characters and 1,419 words, and 114/114 sensitive occurrences recovered. Mean native latency was 1.61 ms per page. These scores apply to the generated development corpus.

The Tesseract installer required Windows elevation. All 18 image pages and 18 scanned PDF pages reached the OCR path and returned executable-missing errors. Mean time to failure was 30.36 ms per image page and 60.81 ms per scanned PDF page. Their recorded deletions and zero recall describe availability in that run. The raw output file retains each page's error.

### Frozen PSM 6 baseline and integrated PSM 3 run at 144 DPI

The [Tesseract 5.5.3 report](evaluation/runs/tesseract5-144dpi/report.json) covers 50 files and 54 page renditions. Native extraction recovered 114/114 sensitive occurrences with zero normalized edits (1.50 ms mean page latency). PNG and scanned PDF OCR produced identical raw strings on every paired page. Each format scored 16.26% CER, 20.30% WER and 106/114 sensitive occurrences. Mean page latency was 391.93 ms for PNG and 420.31 ms for scanned PDF. Multi-column pages accounted for 251 of the 288 word edits per raster format.

The integrated default PSM 3 run reproduced the experiment on all 18 pages per raster format. CER was 4.41% and WER was 6.84%. Ordered recall was 110/114 and exact-literal recall was 112/114. The integrated PSM 6 run reproduced the frozen baseline and added the same diagnostics for comparison. [PSM 3 report](evaluation/runs/integrated-psm3-144dpi/report.json) · [PSM 6 report](evaluation/runs/integrated-psm6-144dpi/report.json)

The optional footer path reproduced the footer-only experiment. It corrected two source pages per raster format and reduced multi-column word edits from 82 to 69 without losing previously credited sensitive occurrences. The experiment's column rule abstained on both remaining interleaved pages. [Integrated footer report](evaluation/runs/integrated-footer-144dpi/report.json)

Set `ocr_timeout` in `process_document`, or pass `--ocr-timeout SECONDS` to either CLI. The finite positive default is 60 seconds per Tesseract process. PDF parsing, rendering and image decoding are outside this timer. A timeout terminates the OCR subprocess, records a failed page and allows subsequent pages to run.

Before evaluation, a bounded preflight checks the engine version, lists languages, and invokes English OCR on a small in-memory image to exercise model loading. A preflight failure publishes a dependency diagnostic in `report.json`, omits accuracy scores and exits with status 2.

After a completed run, `failure_kinds` counts dependency problems, timeouts and other processing failures. Missing expected pages count as processing failures. Top-level CER/WER and recall within each group include failed and missing pages. The `completed_ocr` section measures only expected OCR pages with status `ok` or `empty_text`; it excludes partial results and native extraction. Its edit counts measure transcription differences including reading order. A zero denominator is reported as null. Page-level status, failure kind and method are in [pages.jsonl](evaluation/runs/tesseract5-144dpi/pages.jsonl), with original text and error details in [raw.jsonl](evaluation/runs/tesseract5-144dpi/raw.jsonl).
