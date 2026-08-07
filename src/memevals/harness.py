"""
Agent Harness — the runtime that orchestrates memory ingestion, querying,
stage-level artifact recording, and lifecycle management across a full scenario.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import Scenario, ConversationTurn, Query
from memevals.stages import Stage, StageArtifact
from memevals.tracing import Metrics, SpanKind, Trace, TraceLogger


@dataclass
class QueryResult:
    """The result of a single query against the memory system."""

    query: Query
    answer: str
    latency_ms: float
    trace: Optional[Trace] = None
    error: Optional[str] = None
    # Stage-level artifacts collected during this query's lifecycle
    artifacts: list[StageArtifact] = field(default_factory=list)
    # Map of fact_id -> retrieved context at query time (for stage diagnosis)
    retrieved_context: str = ""


@dataclass
class ScenarioResult:
    """Complete results for one scenario x strategy run."""

    scenario_name: str
    strategy_name: str
    query_results: list[QueryResult]
    metrics: Metrics
    traces: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class AgentHarness:
    """Runtime orchestrator for memory evaluation with stage-level tracing."""

    def __init__(self, trace_logger: Optional[TraceLogger] = None):
        self.trace_logger = trace_logger or TraceLogger()

    def run(
        self,
        scenario: Scenario,
        strategy: BaseMemoryStrategy,
    ) -> ScenarioResult:
        """Run a full scenario against a memory strategy with stage recording."""
        strategy.reset()
        metrics = Metrics()
        query_results: list[QueryResult] = []
        errors: list[str] = []

        # Sort turns chronologically
        sorted_turns = sorted(scenario.turns, key=lambda t: (t.day, t.turn_index))

        # -- Phase 1: Ingest all turns, recording INGEST artifacts --
        ingest_artifacts: dict[tuple[int, int], StageArtifact] = {}

        for turn in sorted_turns:
            try:
                strategy.update(turn)
                metrics.total_turns += 1

                # Record INGEST stage: was the turn stored?
                for fact in turn.facts_injected:
                    stored = strategy.readback(turn.day, turn.turn_index)
                    fact_text_contained = (
                        _text_contains(stored, fact.content)
                        if stored else False
                    )
                    artifact = StageArtifact(
                        stage=Stage.INGEST,
                        query_id="",  # filled later during eval
                        fact_id=fact.fact_id,
                        data={
                            "turn_day": turn.day,
                            "turn_index": turn.turn_index,
                            "turn_text": turn.text,
                            "readback_text": stored,
                            "fact_injected": fact.content,
                            "fact_present_in_readback": fact_text_contained,
                        },
                        passed=fact_text_contained,
                    )
                    ingest_artifacts[(turn.day, turn.turn_index, fact.fact_id)] = artifact

            except Exception as e:
                errors.append(f"Ingest error at D{turn.day}T{turn.turn_index}: {e}")

        # -- Phase 2: Evaluate all queries, recording RETRIEVE + GENERATE --
        for query in scenario.queries:
            artifacts: list[StageArtifact] = []
            try:
                t0 = time.monotonic()
                trace = self.trace_logger.start_trace(
                    f"query:{query.query_id}", SpanKind.RECALL,
                    query_text=query.query_text,
                    difficulty=query.difficulty,
                )
                answer = strategy.recall(query.query_text)
                trace.finish()
                latency_ms = (time.monotonic() - t0) * 1000
                metrics.record_query(latency_ms)
                self.trace_logger.traces.append(trace)

                # Record RETRIEVE artifacts for each expected fact
                for fact_id in query.expected_fact_ids:
                    fact = scenario.get_fact_by_id(fact_id)
                    if fact is None:
                        continue
                    fact_in_context = _text_contains(answer, fact.content)

                    # Copy over the INGEST artifact if it exists
                    ingest_key = (fact.day_injected, fact.turn_injected, fact_id)
                    if ingest_key in ingest_artifacts:
                        ing_art = ingest_artifacts[ingest_key]
                        ing_copy = StageArtifact(
                            stage=Stage.INGEST,
                            query_id=query.query_id,
                            fact_id=fact_id,
                            data=dict(ing_art.data),
                            passed=ing_art.passed,
                        )
                        artifacts.append(ing_copy)

                        # STORE stage: did the fact survive until now?
                        # Check readback after all ingestion is complete
                        stored_now = strategy.readback(
                            fact.day_injected, fact.turn_injected
                        )
                        fact_survived = (
                            _text_contains(stored_now, fact.content)
                            if stored_now else False
                        )
                        artifacts.append(StageArtifact(
                            stage=Stage.STORE,
                            query_id=query.query_id,
                            fact_id=fact_id,
                            data={
                                "readback_now": stored_now,
                                "fact_survived": fact_survived,
                            },
                            passed=fact_survived,
                        ))

                    # RETRIEVE stage
                    artifacts.append(StageArtifact(
                        stage=Stage.RETRIEVE,
                        query_id=query.query_id,
                        fact_id=fact_id,
                        data={
                            "retrieved_context_snippet": answer[:500],
                            "fact_in_context": fact_in_context,
                        },
                        passed=fact_in_context,
                    ))

                query_results.append(QueryResult(
                    query=query,
                    answer=answer,
                    latency_ms=latency_ms,
                    trace=trace,
                    artifacts=artifacts,
                    retrieved_context=answer,
                ))
            except Exception as e:
                errors.append(f"Query error {query.query_id}: {e}")
                query_results.append(QueryResult(
                    query=query,
                    answer=f"[ERROR: {e}]",
                    latency_ms=0,
                    error=str(e),
                ))

        return ScenarioResult(
            scenario_name=scenario.name,
            strategy_name=strategy.name,
            query_results=query_results,
            metrics=metrics,
            traces=self.trace_logger.flush(),
            errors=errors,
        )


def _text_contains(text: Optional[str], fact_content: str) -> bool:
    """Check if `fact_content` is semantically present in `text`.

    Uses keyword overlap — fast, offline, good enough for stage diagnosis.
    For production accuracy, swap in an LLM-based semantic match.
    """
    if not text:
        return False
    text_lower = text.lower()
    fact_lower = fact_content.lower()
    # Check if substantial keywords from the fact appear in the text
    keywords = [w for w in fact_lower.split() if len(w) >= 2]
    if not keywords:
        return fact_lower in text_lower
    matched = sum(1 for kw in keywords if kw in text_lower)
    return matched >= len(keywords) * 0.4  # 40% keyword overlap threshold
