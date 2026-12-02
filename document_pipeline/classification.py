"""Rule-based document classification over existing extraction results."""

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re

from .results import DocumentResult


DEFAULT_RULES = Path(__file__).with_name("classification_rules.json")


@dataclass(frozen=True)
class Cue:
    id: str
    group: str
    weight: int
    pattern: re.Pattern


@dataclass(frozen=True)
class Category:
    label: str
    minimum_score: int
    required_groups: frozenset[str]
    cues: tuple[Cue, ...]


@dataclass(frozen=True)
class ClassifierRules:
    minimum_margin: int
    categories: tuple[Category, ...]


@dataclass(frozen=True)
class ClassificationEvidence:
    label: str
    cue_id: str
    page_number: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ClassificationResult:
    label: str
    reason: str
    scores: dict[str, int]
    evidence: tuple[ClassificationEvidence, ...]


def load_rules(path: str | Path = DEFAULT_RULES) -> ClassifierRules:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    margin = spec["minimum_margin"]
    if type(margin) is not int or margin < 1:
        raise ValueError("minimum_margin must be a positive integer")
    categories = []
    for label, entry in spec["categories"].items():
        if not label.strip() or label == "unknown":
            raise ValueError(f"Invalid or reserved label: {label!r}")
        cues = tuple(Cue(rule["id"], rule["group"], rule["weight"],
                         re.compile(rule["pattern"], re.IGNORECASE | re.MULTILINE))
                     for rule in entry["cues"])
        if any(type(cue.weight) is not int or cue.weight < 1 for cue in cues):
            raise ValueError(f"Cue weights must be positive integers for {label}")
        if len({cue.id for cue in cues}) != len(cues):
            raise ValueError(f"Duplicate cue IDs for {label}")
        required = frozenset(entry["required_groups"])
        if not required.issubset({cue.group for cue in cues}):
            raise ValueError(f"No cue defined for a required group of {label}")
        threshold = entry["minimum_score"]
        if type(threshold) is not int or not 1 <= threshold <= sum(cue.weight for cue in cues):
            raise ValueError(f"Invalid minimum_score for {label}")
        categories.append(Category(label, threshold, required, cues))
    if not categories:
        raise ValueError("At least one known category is required")
    return ClassifierRules(margin, tuple(categories))


@lru_cache(maxsize=1)
def default_rules() -> ClassifierRules:
    return load_rules()


def classify_document(document: DocumentResult, rules: ClassifierRules | None = None) -> ClassificationResult:
    """Return a known label or abstain, with evidence into each page's raw text."""
    rules = rules if rules is not None else default_rules()
    scores = {category.label: 0 for category in rules.categories}
    pages = [page for page in document.pages if page.status == "ok" and page.raw_text.strip()]
    if not pages:
        return ClassificationResult("unknown", "insufficient_text", scores, ())

    evidence = []
    eligible = []
    for category in rules.categories:
        groups = set()
        for cue in category.cues:
            # One credit per cue across all pages, even for a repeating header.
            for page in pages:
                match = cue.pattern.search(page.raw_text)
                if match and match.group().strip():
                    scores[category.label] += cue.weight
                    groups.add(cue.group)
                    evidence.append(ClassificationEvidence(category.label, cue.id, page.page_number,
                                                           match.start(), match.end(), match.group()))
                    break
        if scores[category.label] >= category.minimum_score and category.required_groups.issubset(groups):
            eligible.append(category.label)

    eligible.sort(key=lambda label: (-scores[label], label))
    if not eligible:
        label, reason = "unknown", "no_supported_match"
    elif len(eligible) > 1 and scores[eligible[0]] - scores[eligible[1]] < rules.minimum_margin:
        label, reason = "unknown", "ambiguous"
    else:
        label, reason = eligible[0], "supported_match"
    return ClassificationResult(label, reason, scores, tuple(evidence))
