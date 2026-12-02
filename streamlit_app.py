"""Local Streamlit interface for the document pipeline."""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import streamlit as st

from document_pipeline import process_document
from document_pipeline.classification import ClassificationResult, classify_document
from document_pipeline.openai_provider import DEFAULT_MODEL, OpenAIProvider
from document_pipeline.results import DocumentResult
from document_pipeline.structured_extraction import SCHEMA_DIR, StructuredResult, extract_structured, load_schema
from document_pipeline.summarization import SummaryResult, summarize_document


FILE_TYPES = ("pdf", "png", "jpg", "jpeg")
UPLOAD_LIMIT_MB = 25
SCHEMAS = {"Automatic": None, "Invoice": "invoice", "Business correspondence": "business_correspondence"}
LABELS = {
    "ok": "Complete", "pdf_native": "Native PDF text", "tesseract": "Tesseract OCR", "none": "No extraction",
    "openai_response_interrupted": "The OpenAI response was interrupted. Local results are still available.",
}
TEXTLESS_EXPLANATION = "A page with no recovered text may be blank or unreadable."
STATUS_COLORS = {
    "ok": "green", "found": "green", "partial": "orange", "needs_review": "orange",
    "missing": "gray", "ambiguous": "orange", "unverified": "orange",
    "failed": "red", "provider_error": "red", "invalid_response": "red",
}


@dataclass
class Workspace:
    document: DocumentResult
    classification: ClassificationResult
    classification_latency_s: float
    structured: StructuredResult | None = None
    summary: SummaryResult | None = None


def label(value):
    translated = value.replace("_", " ")
    return LABELS.get(value, translated[:1].upper() + translated[1:])


def status_badge(status, text=None):
    st.badge(text or label(status), color=STATUS_COLORS.get(status, "gray"))


def process_upload(name, data, footer_correction):
    suffix = Path(name).suffix.lower()
    if suffix.lstrip(".") not in FILE_TYPES:
        raise ValueError("Choose a PDF, PNG or JPEG file.")
    if len(data) > UPLOAD_LIMIT_MB * 1024 * 1024:
        raise ValueError(f"The upload exceeds {UPLOAD_LIMIT_MB} MB.")
    with TemporaryDirectory(prefix="document-demo-") as directory:
        path = Path(directory) / f"upload{suffix}"
        path.write_bytes(data)
        document = process_document(path, footer_correction=footer_correction)
        # Some I/O errors include the staged path in their exception message.
        document = replace(document, source_file=name)
        for result in (document, *document.pages):
            if result.error:
                result.error = result.error.replace(str(path), name)
    started = perf_counter()
    classification = classify_document(document)
    return Workspace(document, classification, perf_counter() - started)


def source_coverage(document):
    pages_with_text = [page.page_number for page in document.pages
                       if page.status in {"ok", "partial"} and page.raw_text.strip()]
    empty_text_pages = [page.page_number for page in document.pages
                        if page.status in {"ok", "empty_text"} and not page.raw_text.strip()]
    partial_pages = [page.page_number for page in document.pages if page.status == "partial"]
    failed_pages = [page.page_number for page in document.pages if page.status == "failed"]
    details = []
    if empty_text_pages:
        details.append("Pages with no recovered text · " + ", ".join(map(str, empty_text_pages)) + ".")
        details.append(TEXTLESS_EXPLANATION)
    if partial_pages:
        details.append("Pages with partial extraction · " + ", ".join(map(str, partial_pages)) + ".")
    if failed_pages:
        details.append("Pages where extraction failed · " + ", ".join(map(str, failed_pages)) + ".")
    if not pages_with_text:
        status = "no_usable_text"
        message = "Source coverage · No usable page text."
    elif details or document.status != "ok":
        status = "limited"
        message = "Source coverage · Limited."
    else:
        status = "text_recovered"
        message = "Source coverage · Text recovered from every page."
    return {
        "status": status,
        "pages_with_text": pages_with_text,
        "empty_text_pages": empty_text_pages,
        "partial_pages": partial_pages,
        "failed_pages": failed_pages,
        "message": " ".join((message, *details)),
    }


def results_json(workspace):
    return json.dumps({**asdict(workspace), "source_coverage": source_coverage(workspace.document)},
                      ensure_ascii=False, indent=2)


def show_pages(document):
    if not document.pages:
        st.info("No pages are available for this document.")
        return
    pages = {page.page_number: page for page in document.pages}
    number = st.selectbox("Page", list(pages), format_func=lambda value: f"Page {value}", key="page_number")
    page = pages[number]
    status_badge(page.status)
    st.caption(f"{label(page.method)} · {page.latency_s:.3f} s")
    if page.failure_kind:
        st.caption(f"Failure type · {label(page.failure_kind)}")
    if page.error:
        st.error(page.error)
    for warning in page.warnings:
        st.warning(warning)
    if not page.raw_text.strip():
        if page.status in {"ok", "empty_text"}:
            st.info(TEXTLESS_EXPLANATION)
        else:
            st.info("No text is available for this page.")
        return
    st.markdown("**Raw extracted text**")
    st.code(page.raw_text, language=None, wrap_lines=True, height=360)
    if page.spatial and page.spatial.reading_order:
        view = page.spatial.reading_order
        with st.expander("Footer-adjusted reading order"):
            st.caption(label(view.reason))
            if view.changed:
                st.code(view.text, language=None, wrap_lines=True)


def show_classification(workspace):
    result = workspace.classification
    with st.expander("Classification details"):
        st.caption(f"{label(result.reason)} · {workspace.classification_latency_s:.4f} s")
        if result.scores:
            st.text(" · ".join(f"{label(category)} {score}" for category, score in result.scores.items()))
        if not result.evidence:
            st.caption("No classification evidence was found.")
        for evidence in result.evidence:
            st.caption(f"Page {evidence.page_number} · {label(evidence.label)} · {label(evidence.cue_id)}")
            st.code(evidence.text, language=None, wrap_lines=True)


def llm_available(document):
    if not any(page.status in {"ok", "partial"} and page.raw_text.strip() for page in document.pages):
        st.info("This action requires usable page text.")
        return False
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        st.info("Set OPENAI_API_KEY before launching the app to enable this action.")
        return False
    return True


def openai_provider():
    return OpenAIProvider(model=os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL)


def show_llm_result(result):
    status_badge(result.status)
    timing = f"Total {result.latency_s:.3f} s"
    if result.provider_latency_s is not None:
        timing += f" · API {result.provider_latency_s:.3f} s"
    if result.model:
        timing += f" · {result.model}"
    st.caption(timing)
    if result.usage is not None:
        usage = result.usage
        st.caption("Tokens · " + " · ".join(
            f"{name} {value:,}" if value is not None else f"{name} unavailable"
            for name, value in (
                ("Input", usage.input_tokens), ("Output", usage.output_tokens), ("Total", usage.total_tokens)
            )
        ))
    else:
        st.caption("Token usage unavailable.")
    if result.reason:
        if result.status in {"provider_error", "invalid_response"}:
            st.error(label(result.reason))
        else:
            st.warning(label(result.reason))


def clear_structured(workspace):
    workspace.structured = None


def show_field_evidence(name, field):
    by_evidence = {}
    for candidate in field.candidates:
        by_evidence.setdefault(candidate.evidence, []).append(candidate)

    with st.expander(f"{label(name)} source evidence"):
        for evidence, candidates in by_evidence.items():
            if evidence is not None:
                st.caption(f"Page {evidence.page_number} · Characters {evidence.start}–{evidence.end}")
                if field.status == "ambiguous" and len(by_evidence) > 1:
                    values = dict.fromkeys(c.value for c in candidates if c.value is not None)
                    if values:
                        st.text("Supports " + " · ".join(values))
                st.code(evidence.quote, language=None, wrap_lines=True)
            for candidate in candidates:
                if evidence is None:
                    st.text(candidate.literal)
                if candidate.issue:
                    st.caption(label(candidate.issue))


def show_structured(workspace):
    st.subheader("Structured extraction")
    st.caption("Running extraction sends page text to OpenAI. Each field is checked against its source.")
    schema_choice = st.selectbox("Schema", list(SCHEMAS), key="schema_choice",
                                 on_change=clear_structured, args=(workspace,))
    schema_id = SCHEMAS[schema_choice]
    available = llm_available(workspace.document)
    if not schema_id and workspace.classification.label == "unknown":
        st.info("Automatic selection found no supported category. Choose a schema if you know the document type.")
        available = False
    if st.button("Extract fields", key="extract_fields", disabled=not available):
        schema = load_schema(SCHEMA_DIR / f"{schema_id}.json") if schema_id else None
        with st.spinner("Extracting fields and verifying evidence…"):
            workspace.structured = extract_structured(workspace.document, openai_provider(), schema)

    result = workspace.structured
    if result is None:
        if available:
            st.caption("Select Extract fields to run the selected schema.")
        return
    show_llm_result(result)
    if result.schema_id:
        st.caption(f"Result schema · {label(result.schema_id)} v{result.schema_version}")
    if result.required_unresolved:
        st.warning("Required fields to review · " + ", ".join(map(label, result.required_unresolved)))
    for name, field in result.fields.items():
        with st.container(border=True):
            st.markdown(f"**{label(name)}**")
            status_badge(field.status)
            if field.value is not None:
                st.text(field.value)
            if field.status == "ambiguous":
                values = dict.fromkeys(c.value for c in field.candidates if c.value is not None)
                if values:
                    st.text("Possible values · " + " · ".join(values))
            if field.candidates:
                show_field_evidence(name, field)


def show_summary(workspace):
    st.subheader("Document summary")
    st.caption("Generating a summary sends page text to OpenAI. The result uses verified source excerpts.")
    available = llm_available(workspace.document)
    if st.button("Generate summary", key="generate_summary", disabled=not available):
        with st.spinner("Selecting and verifying source excerpts…"):
            workspace.summary = summarize_document(workspace.document, openai_provider())

    result = workspace.summary
    if result is None:
        return
    show_llm_result(result)
    if result.rejected_excerpts:
        st.caption(f"Rejected excerpts · {result.rejected_excerpts}")
    for heading, excerpts in (("Overview", result.overview), ("Key points", result.key_points)):
        if excerpts:
            st.markdown(f"**{heading}**")
            for excerpt in excerpts:
                st.caption(f"Page {excerpt.page_number}")
                st.code(excerpt.text, language=None, wrap_lines=True)


def main():
    st.set_page_config(page_title="Intelligent Document Pipeline", layout="wide")
    st.title("Intelligent Document Pipeline")
    st.caption("Inspect extracted text, trace findings to source pages, and export the results.")
    with st.sidebar:
        st.header("Source document")
        uploaded = st.file_uploader("Upload one document", type=FILE_TYPES, max_upload_size=UPLOAD_LIMIT_MB)
        footer_correction = st.checkbox("Enable OCR footer correction", help="Adds a separate reading-order view.")
        run = st.button("Process document", type="primary", key="process_document", disabled=uploaded is None)
        st.caption("Text extraction and classification run locally.")

    name = uploaded.name.replace("\\", "/").rsplit("/", 1)[-1] if uploaded is not None else ""
    data = uploaded.getvalue() if uploaded is not None else None
    identity = (name, sha256(data).hexdigest(), footer_correction) if data is not None else None
    if st.session_state.get("active_document") != identity:
        st.session_state["active_document"] = identity
        for key in ("workspace", "page_number", "schema_choice"):
            st.session_state.pop(key, None)
    if run and data is not None:
        st.session_state.pop("workspace", None)
        try:
            with st.spinner("Extracting page text and classifying the document…"):
                st.session_state["workspace"] = process_upload(name, data, footer_correction)
        except OSError:
            st.error("The upload could not be staged. Check that the temporary directory is writable.")
        except ValueError as error:
            st.error(str(error))

    workspace = st.session_state.get("workspace")
    if workspace is None:
        with st.container(border=True):
            st.subheader("Review a document")
            st.write("Upload a PDF, PNG or JPEG and select **Process document** to begin.")
        return

    document = workspace.document
    st.text(document.source_file)
    status_badge(document.status, "Processed" if document.status == "ok" else None)
    if document.error:
        st.error(document.error)
    columns = st.columns(3)
    columns[0].metric("Classification", label(workspace.classification.label), border=True)
    columns[1].metric("Pages", len(document.pages), border=True)
    columns[2].metric("Extraction time", f"{document.latency_s:.3f} s", border=True)
    coverage = source_coverage(document)
    if coverage["status"] == "text_recovered":
        st.caption(coverage["message"])
    else:
        st.warning(coverage["message"])
    show_classification(workspace)

    pages_tab, fields_tab, summary_tab = st.tabs(["Pages", "Structured fields", "Summary"])
    with pages_tab:
        show_pages(document)
    with fields_tab:
        show_structured(workspace)
    with summary_tab:
        show_summary(workspace)
    with st.sidebar:
        st.download_button("Download results JSON", results_json(workspace),
                           file_name=f"{Path(name).stem}-results.json", mime="application/json", on_click="ignore")


if __name__ == "__main__":
    main()
