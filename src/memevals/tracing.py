"""
Lightweight observability layer for Agent memory operations.

Design principle: every meaningful operation (turn ingestion, memory recall,
LLM call) produces a Span. Spans form a tree that can be rendered as a
flame graph or timeline, making it easy to answer:
- Where did the latency go?
- Which memory tier served this query?
- What was the token cost of this recall?

No external dependencies — pure Python, ~200 lines. Production deployments
can swap in OpenTelemetry by implementing the same interface.
"""

import time
import json
from dataclasses import dataclass, field
from typing import Any, Optional
from enum import Enum


class SpanKind(str, Enum):
    INGEST = "ingest"         # Turn ingestion into memory
    RECALL = "recall"         # Memory recall query
    LLM_CALL = "llm_call"     # LLM API invocation
    SUMMARIZE = "summarize"   # Summarization step
    EMBED = "embed"           # Embedding computation
    RETRIEVE = "retrieve"     # Vector / keyword search


@dataclass
class Span:
    """A single timed operation in the agent lifecycle."""

    name: str
    kind: SpanKind
    start_time: float = field(default_factory=time.monotonic)
    end_time: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    children: list["Span"] = field(default_factory=list)
    parent: Optional["Span"] = None

    @property
    def duration_ms(self) -> float:
        if self.end_time is None:
            return time.monotonic() - self.start_time
        return (self.end_time - self.start_time) * 1000

    def child(self, name: str, kind: SpanKind, **meta) -> "Span":
        s = Span(name=name, kind=kind, metadata=meta)
        s.parent = self
        self.children.append(s)
        return s

    def finish(self) -> None:
        self.end_time = time.monotonic()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "kind": self.kind.value,
            "duration_ms": round(self.duration_ms, 2),
            "metadata": self.metadata,
            "children": [c.to_dict() for c in self.children],
        }


@dataclass
class Trace:
    """Root span for a complete operation trace."""

    root: Span
    created_at: float = field(default_factory=time.monotonic)

    def finish(self) -> None:
        self.root.finish()

    def to_json(self) -> str:
        return json.dumps(self.root.to_dict(), ensure_ascii=False, indent=2)


@dataclass
class Metrics:
    """Aggregated metrics across a full scenario run.

    Collected automatically by the harness; no manual instrumentation needed.
    """

    total_turns: int = 0
    total_queries: int = 0
    total_llm_calls: int = 0
    total_tokens_in: int = 0
    total_tokens_out: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0

    # Per-query latency percentiles (collected as list, computed at end)
    query_latencies_ms: list[float] = field(default_factory=list)

    def record_query(self, latency_ms: float) -> None:
        self.total_queries += 1
        self.query_latencies_ms.append(latency_ms)
        self.total_latency_ms += latency_ms

    def record_llm_call(self, tokens_in: int, tokens_out: int, cost: float) -> None:
        self.total_llm_calls += 1
        self.total_tokens_in += tokens_in
        self.total_tokens_out += tokens_out
        self.total_cost_usd += cost

    def summary(self) -> dict[str, Any]:
        if not self.query_latencies_ms:
            return {"error": "no queries recorded"}
        sorted_lat = sorted(self.query_latencies_ms)
        n = len(sorted_lat)
        return {
            "total_turns": self.total_turns,
            "total_queries": self.total_queries,
            "total_llm_calls": self.total_llm_calls,
            "total_tokens_in": self.total_tokens_in,
            "total_tokens_out": self.total_tokens_out,
            "total_cost_usd": round(self.total_cost_usd, 4),
            "latency_p50_ms": round(sorted_lat[n // 2], 2),
            "latency_p95_ms": round(sorted_lat[int(n * 0.95)], 2),
            "latency_p99_ms": round(sorted_lat[int(n * 0.99)], 2),
            "latency_mean_ms": round(self.total_latency_ms / n, 2),
        }


class TraceLogger:
    """Simple structured logger for agent operations.

    Usage:
        logger = TraceLogger()
        with logger.span("ingest_day3", SpanKind.INGEST):
            memory.update(turn)
    """

    def __init__(self):
        self.traces: list[Trace] = []

    def start_trace(self, name: str, kind: SpanKind, **meta) -> Trace:
        root = Span(name=name, kind=kind, metadata=meta)
        trace = Trace(root=root)
        return trace

    def log_event(self, event: str, **meta) -> None:
        """Log a point-in-time event (not a span)."""
        pass  # Hook for structured logging — wire to your logging framework

    def flush(self) -> list[dict]:
        """Return all traces as dictionaries for serialization."""
        return [t.root.to_dict() for t in self.traces]
