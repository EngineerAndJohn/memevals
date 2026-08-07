"""
Stage-level failure diagnosis for memory evaluation.

Every query evaluation decomposes into 5 sequential stages.
Each stage produces an artifact; when a query fails, we compare
artifacts across stages to pinpoint which stage is responsible.

Design stolen from SubtleMemory (Yummytanmo/SubtleMemory, 2026)
and MELT's per-axis reporting (shisa-ai/MELT).
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Any


class Stage(str, Enum):
    """Five stages a query passes through in a memory system."""

    INGEST = "ingest"       # Raw turn → memory system write
    STORE = "store"         # Memory persistence / consolidation / decay
    RETRIEVE = "retrieve"   # Query → search memory → return context
    GENERATE = "generate"   # Context + query → LLM → answer
    JUDGE = "judge"         # Answer + ground truth → judge → score


@dataclass
class StageArtifact:
    """Snapshot of what happened at one stage for one query.

    The `data` field is stage-specific:
    - INGEST: {"turn_text": str, "stored": bool, "fact_present": bool}
    - STORE:  {"readback_text": str | None, "fact_survived": bool}
    - RETRIEVE: {"retrieved_context": str, "fact_in_context": bool, "rank": int | None}
    - GENERATE: {"answer": str, "context_used": str}
    - JUDGE: {"verdict": str, "confidence": float, "reasoning": str}
    """

    stage: Stage
    query_id: str
    fact_id: str
    data: dict[str, Any] = field(default_factory=dict)
    passed: bool = True
    error: Optional[str] = None


@dataclass
class StageDiagnosis:
    """Per-fact diagnosis: which stage caused the failure (if any)."""

    fact_id: str
    fact_content: str
    final_recalled: bool          # Did the judge say this fact was recalled?
    final_partial: bool           # Did the judge say partially recalled?

    # Stage-by-stage verdict
    ingest_ok: bool = True        # Fact was present when turn was ingested
    store_ok: bool = True         # Fact survived storage (readback found it)
    retrieve_ok: bool = True      # Fact appeared in retrieved context
    generate_ok: bool = True      # Answer correctly uses the fact
    judge_ok: bool = True         # Judge verdict looks correct

    # The bottleneck stage (first failing stage)
    bottleneck: Optional[Stage] = None

    artifacts: list[StageArtifact] = field(default_factory=list)
    detail: str = ""

    def determine_bottleneck(self) -> Optional[Stage]:
        """Find the first failing stage in pipeline order."""
        if not self.ingest_ok:
            self.bottleneck = Stage.INGEST
        elif not self.store_ok:
            self.bottleneck = Stage.STORE
        elif not self.retrieve_ok:
            self.bottleneck = Stage.RETRIEVE
        elif not self.generate_ok:
            self.bottleneck = Stage.GENERATE
        elif not self.judge_ok:
            self.bottleneck = Stage.JUDGE
        else:
            self.bottleneck = None  # All stages passed
        return self.bottleneck


@dataclass
class AttributionSummary:
    """Aggregated failure attribution across all queries in a run.

    Answers: "If I fix one thing, what should it be?"
    """

    total_facts: int = 0
    total_recalled: int = 0
    total_partial: int = 0
    total_missed: int = 0

    ingest_failures: int = 0      # Lost during ingestion
    store_failures: int = 0       # Lost during consolidation/decay
    retrieve_failures: int = 0    # Retrieval didn't find it
    generate_failures: int = 0    # LLM had it but misused it
    judge_failures: int = 0       # Judge error (false negative)
    unassigned: int = 0           # Can't determine

    @property
    def total_failures(self) -> int:
        return self.total_missed + self.total_partial

    def primary_bottleneck(self) -> tuple[str, float]:
        """Return (stage_name, fraction_of_failures) for the biggest bottleneck."""
        if self.total_failures == 0:
            return ("none", 0.0)

        candidates = [
            (Stage.INGEST, self.ingest_failures),
            (Stage.STORE, self.store_failures),
            (Stage.RETRIEVE, self.retrieve_failures),
            (Stage.GENERATE, self.generate_failures),
            (Stage.JUDGE, self.judge_failures),
        ]
        stage, count = max(candidates, key=lambda x: x[1])
        return (stage.value, count / self.total_failures)
