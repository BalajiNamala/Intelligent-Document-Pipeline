"""Schema-driven candidate extraction with local text and evidence validation."""

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Protocol

from .classification import classify_document
from .results import DocumentResult


SCHEMA_DIR = Path(__file__).with_name("structured_schemas")
MAX_TEXT_CHARS = 24_000
DECIMAL_AMOUNT = re.compile(r"[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


@dataclass(frozen=True)
class FieldSpec:
    name: str
    type: str
    description: str
    required: bool
    prefix: re.Pattern
    suffix: re.Pattern
    conflict_check: bool = False


@dataclass(frozen=True)
class ExtractionSchema:
    id: str
    version: int
    fields: tuple[FieldSpec, ...]


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None


@dataclass(frozen=True)
class ProviderResponse:
    candidates: object = None
    model: str | None = None
    usage: TokenUsage | None = None
    error: str | None = None


class Provider(Protocol):
    def __call__(self, pages: dict[int, str], schema: dict) -> ProviderResponse: ...


@dataclass(frozen=True)
class Evidence:
    page_number: int
    start: int
    end: int
    quote: str


@dataclass(frozen=True)
class Candidate:
    literal: str
    value: str | None = None
    evidence: Evidence | None = None
    issue: str | None = None


@dataclass(frozen=True)
class FieldResult:
    status: str
    value: str | None
    candidates: tuple[Candidate, ...]


@dataclass
class StructuredResult:
    status: str
    document_id: str | None
    schema_id: str | None = None
    schema_version: int | None = None
    fields: dict[str, FieldResult] = field(default_factory=dict)
    required_unresolved: list[str] = field(default_factory=list)
    model: str | None = None
    usage: TokenUsage | None = None
    provider_latency_s: float | None = None
    latency_s: float = 0.0
    reason: str | None = None


def load_schema(path: str | Path) -> ExtractionSchema:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    schema_id, version = spec["id"], spec["version"]
    if not isinstance(schema_id, str) or not schema_id.strip() or type(version) is not int or version < 1:
        raise ValueError("Schema requires a nonempty id and a positive integer version")
    fields = []
    for entry in spec["fields"]:
        name, kind, description, required = (entry[k] for k in ("name", "type", "description", "required"))
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or kind not in {"text", "date", "decimal", "currency"}:
            raise ValueError(f"Invalid field name or type: {name}")
        if not isinstance(description, str) or not description.strip() or type(required) is not bool:
            raise ValueError(f"Invalid description or required flag: {name}")
        conflict_check = entry.get("conflict_check", False)
        if type(conflict_check) is not bool or (conflict_check and kind != "decimal"):
            raise ValueError(f"Conflict check requires a boolean and a decimal field when enabled: {name}")
        fields.append(FieldSpec(name, kind, description, required, re.compile(entry["prefix"], re.IGNORECASE),
                                re.compile(entry.get("suffix", r"[ \t]*[,.]?[ \t]*"), re.IGNORECASE),
                                conflict_check))
    if not fields or len({f.name for f in fields}) != len(fields):
        raise ValueError("Schema requires a nonempty list of unique fields")
    return ExtractionSchema(schema_id, version, tuple(fields))


def response_schema(schema: ExtractionSchema) -> dict:
    properties = {}
    for item in schema.fields:
        properties[item.name] = {
            "type": "array",
            "description": item.description + " Return every distinct plausible value, or an empty array.",
            "items": {
                "type": "object", "additionalProperties": False, "required": ["literal", "page", "quote"],
                "properties": {
                    "literal": {"type": "string", "description": "Exact printed field value"},
                    "page": {"type": "integer", "description": "Source page number"},
                    "quote": {"type": "string", "description": "Exact excerpt from the start of the field label through the value"},
                },
            },
        }
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def valid_response(payload, schema):
    if not isinstance(payload, dict) or payload.keys() != {f.name for f in schema.fields}:
        return False
    return all(isinstance(items, list) and all(
        isinstance(item, dict) and item.keys() == {"literal", "page", "quote"}
        and isinstance(item["literal"], str) and item["literal"].strip()
        and type(item["page"]) is int and isinstance(item["quote"], str) and item["quote"].strip()
        for item in items) for items in payload.values())


def normalized_values(kind, literal):
    if kind == "text":
        if any(c in literal for c in "\r\n") or literal.strip().casefold() in {"n/a", "not available", "-", "—"}:
            raise ValueError("expected_single_line_value")
        return [literal.strip()]
    if kind == "currency":
        if re.fullmatch(r"[A-Z]{3}", literal):
            return [literal]
        raise ValueError("expected_currency_code")
    if kind == "decimal":
        if not DECIMAL_AMOUNT.fullmatch(literal):
            raise ValueError("expected_decimal_amount")
        number = Decimal(literal.replace(",", "").replace("−", "-"))
        return [format(number, "f")]
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", literal):
        return [date.fromisoformat(literal).isoformat()]
    dates = set()
    for fmt in ("%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            dates.add(datetime.strptime(literal, fmt).date().isoformat())
        except ValueError:
            continue
    if not dates:
        raise ValueError("expected_date")
    return sorted(dates)


def matches_field_context(spec, prefix, suffix):
    return spec.prefix.fullmatch(prefix.lstrip(" \t")) and spec.suffix.fullmatch(suffix)


def locate_candidate(item, spec, pages):
    literal, quote, number = item["literal"], item["quote"], item["page"]
    text = pages.get(number, "")
    matches = []
    for quote_match in re.finditer(re.escape(quote), text):
        quote_start = quote_match.start()
        if text[text.rfind("\n", 0, quote_start) + 1:quote_start].strip():
            continue  # A quote starting inside "Subtotal" cannot serve as a "Total" label.
        for match in re.finditer(re.escape(literal), quote):
            value_end = quote_start + match.end()
            line_end = text.find("\n", value_end)
            suffix = text[value_end:line_end if line_end != -1 else len(text)].removesuffix("\r")
            if matches_field_context(spec, quote[:match.start()], suffix):
                matches.append(Evidence(number, quote_start, quote_match.end(), quote))
    if not matches:
        return [Candidate(literal, issue="quote_or_field_context_not_verified")]
    if len(matches) > 1:
        return [Candidate(literal, evidence=evidence, issue="nonunique_evidence") for evidence in matches]
    try:
        values = normalized_values(spec.type, literal)
    except ValueError:
        return [Candidate(literal, evidence=matches[0], issue="invalid_value_type")]
    return [Candidate(literal, value, matches[0]) for value in values]


def source_conflicts(spec, pages):
    """Return distinct, contextual amounts only when at least two disagree."""
    by_value = {}
    for number, text in pages.items():
        for match in re.finditer(r"[^\n]+", text):
            line = match.group().removesuffix("\r")
            for amount in DECIMAL_AMOUNT.finditer(line):
                if not matches_field_context(spec, line[:amount.start()], line[amount.end():]):
                    continue
                literal = amount.group()
                value = normalized_values(spec.type, literal)[0]
                evidence = Evidence(number, match.start(), match.start() + len(line), line)
                by_value.setdefault(Decimal(value), Candidate(literal, value, evidence))
    return tuple(by_value.values()) if len(by_value) > 1 else ()


def resolve_field(items, spec, pages):
    candidates = tuple(dict.fromkeys(candidate for item in items for candidate in locate_candidate(item, spec, pages)))
    if spec.conflict_check and (conflicts := source_conflicts(spec, pages)):
        return FieldResult("ambiguous", None, tuple(dict.fromkeys((*candidates, *conflicts))))
    values = {Decimal(c.value) if spec.type == "decimal" else c.value
              for c in candidates if c.value is not None}
    if len(values) > 1 or any(c.issue == "nonunique_evidence" for c in candidates):
        return FieldResult("ambiguous", None, candidates)
    if values:
        return FieldResult("found", next(c.value for c in candidates if c.value is not None), candidates)
    return FieldResult("unverified" if candidates else "missing", None, candidates)


def _extract(document, provider, schema, result):
    if document.status == "partial" or any(p.status in {"partial", "failed"} for p in document.pages):
        result.status, result.reason = "incomplete_source", "page_extraction_incomplete"
        return
    pages = {p.page_number: p.raw_text for p in document.pages if p.status == "ok" and p.raw_text.strip()}
    if not pages:
        result.status, result.reason = "no_text", "no_usable_page_text"
        return
    if sum(map(len, pages.values())) > MAX_TEXT_CHARS:
        result.status, result.reason = "input_too_large", "text_character_limit_exceeded"
        return
    if schema is None:
        classification = classify_document(document)
        label = classification.label
        path = SCHEMA_DIR / f"{label}.json"
        if label == "unknown" or not re.fullmatch(r"[a-z][a-z0-9_]*", label) or not path.is_file():
            result.status, result.reason = "unsupported_document", classification.reason
            return
        schema = load_schema(path)

    result.schema_id, result.schema_version = schema.id, schema.version
    started = perf_counter()
    response = provider(pages, response_schema(schema))
    result.provider_latency_s = perf_counter() - started
    result.model, result.usage = response.model, response.usage
    if response.error:
        result.status, result.reason = "provider_error", response.error
        return
    if not valid_response(response.candidates, schema):
        result.status, result.reason = "invalid_response", "response_schema_mismatch"
        return
    result.fields = {item.name: resolve_field(response.candidates[item.name], item, pages) for item in schema.fields}
    result.required_unresolved = [item.name for item in schema.fields
                                  if item.required and result.fields[item.name].status != "found"]
    ambiguous_or_unverified = any(f.status in {"ambiguous", "unverified"} for f in result.fields.values())
    result.status = "needs_review" if result.required_unresolved or ambiguous_or_unverified else "ok"
    if result.required_unresolved:
        result.reason = "required_fields_unresolved"
    elif ambiguous_or_unverified:
        result.reason = "fields_need_verification"


def extract_structured(document: DocumentResult, provider: Provider,
                       schema: ExtractionSchema | None = None) -> StructuredResult:
    started = perf_counter()
    result = StructuredResult("no_text", document.document_id)
    if schema:
        result.schema_id, result.schema_version = schema.id, schema.version
    _extract(document, provider, schema, result)
    result.latency_s = perf_counter() - started
    return result
