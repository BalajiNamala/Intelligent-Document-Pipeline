from dataclasses import dataclass, field

from .spatial import SpatialText


@dataclass
class PageResult:
    page_number: int
    raw_text: str = ""
    method: str = "none"
    status: str = "failed"
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    latency_s: float = 0.0
    metadata: dict = field(default_factory=dict)
    failure_kind: str | None = None
    spatial: SpatialText | None = None

    def record_failure(self, exc):
        self.status = "failed"
        self.error = f"{type(exc).__name__}: {exc}"
        self.failure_kind = getattr(exc, "failure_kind", "processing")


@dataclass
class DocumentResult:
    source_file: str
    document_id: str | None = None  # SHA-256 of the input file
    status: str = "failed"
    error: str | None = None
    latency_s: float = 0.0
    metadata: dict = field(default_factory=dict)
    pages: list[PageResult] = field(default_factory=list)
