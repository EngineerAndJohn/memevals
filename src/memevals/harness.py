"""
Agent Harness — the runtime that orchestrates memory ingestion, querying,
stage-level artifact recording, and lifecycle management across a full scenario.

Key design decision: queries are evaluated AT the day they're asked, so the
memory system has only seen turns up to that day. This makes "easy" queries
(same-day) actually easy and "hard" queries (5+ days ago) genuinely hard.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import Scenario, ConversationTurn, Query
from memevals.stages import Stage, StageArtifact
from memevals.text_utils import text_contains
from memevals.tracing import Metrics, SpanKind, Trace, TraceLogger


@dataclass
class QueryResult:
    """The result of a single query against the memory system."""

    query: Query
    answer: str
    latency_ms: float
    trace: Optional[Trace] = None
    error: Optional[str] = None
    artifacts: list[StageArtifact] = field(default_factory=list)
    retrieved_context: str = ""
    # Day on which this query was actually evaluated
    evaluated_at_day: int = 0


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
        """Run scenario with interleaved ingestion and query evaluation.

        For each day in chronological order:
        1. Ingest all turns for that day → memory learns
        2. Evaluate any queries scheduled for that day → recall tested
        This ensures the memory system only sees information up to the
        query's day, making temporal difficulty real.
        """
        strategy.reset()
        metrics = Metrics()
        query_results: list[QueryResult] = []
        errors: list[str] = []

        # Index queries by the day they're asked
        queries_by_day: dict[int, list[Query]] = {}
        for q in scenario.queries:
            queries_by_day.setdefault(q.day_asked, []).append(q)

        # Index turns by day
        turns_by_day: dict[int, list[ConversationTurn]] = {}
        for t in scenario.turns:
            turns_by_day.setdefault(t.day, []).append(t)

        # Ingest artifacts: (day, turn_index, fact_id) -> StageArtifact
        ingest_artifacts: dict[tuple[int, int, str], StageArtifact] = {}

        # Process day by day
        for day in range(1, scenario.num_days + 1):
            day_turns = sorted(
                turns_by_day.get(day, []), key=lambda t: t.turn_index
            )

            # -- Ingest turns for this day --
            for turn in day_turns:
                try:
                    t_start = time.monotonic()
                    strategy.update(turn)
                    wt_ms = (time.monotonic() - t_start) * 1000
                    metrics.record_ingest(wt_ms)

                    for fact in turn.facts_injected:
                        stored = strategy.readback(turn.day, turn.turn_index)
                        fact_ok = (
                            text_contains(stored, fact.content)
                            if stored else False
                        )
                        ingest_artifacts[(turn.day, turn.turn_index, fact.fact_id)] = (
                            StageArtifact(
                                stage=Stage.INGEST,
                                query_id="",
                                fact_id=fact.fact_id,
                                data={
                                    "turn_day": turn.day,
                                    "turn_index": turn.turn_index,
                                    "turn_text": turn.text,
                                    "readback_text": stored,
                                    "fact_injected": fact.content,
                                    "fact_present_in_readback": fact_ok,
                                },
                                passed=fact_ok,
                            )
                        )
                except Exception as e:
                    errors.append(f"Ingest error D{day}T{turn.turn_index}: {e}")

            # -- Evaluate queries for this day --
            for query in queries_by_day.get(day, []):
                qr = self._evaluate_query(
                    query, strategy, scenario, ingest_artifacts, metrics
                )
                qr.evaluated_at_day = day
                query_results.append(qr)

        # Evaluate any queries scheduled after the last day
        for query in queries_by_day.get(scenario.num_days + 1, []):
            qr = self._evaluate_query(
                query, strategy, scenario, ingest_artifacts, metrics
            )
            qr.evaluated_at_day = scenario.num_days
            query_results.append(qr)

        return ScenarioResult(
            scenario_name=scenario.name,
            strategy_name=strategy.name,
            query_results=query_results,
            metrics=metrics,
            traces=self.trace_logger.flush(),
            errors=errors,
        )

    def _evaluate_query(
        self,
        query: Query,
        strategy: BaseMemoryStrategy,
        scenario: Scenario,
        ingest_artifacts: dict,
        metrics: Metrics,
    ) -> QueryResult:
        """Evaluate a single query, recording stage artifacts."""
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
            rt_ms = (time.monotonic() - t0) * 1000
            metrics.record_query(rt_ms)
            self.trace_logger.traces.append(trace)

            for fact_id in query.expected_fact_ids:
                fact = scenario.get_fact_by_id(fact_id)
                if fact is None:
                    continue

                fact_in_context = text_contains(answer, fact.content)
                ingest_key = (fact.day_injected, fact.turn_injected, fact_id)

                # INGEST artifact
                if ingest_key in ingest_artifacts:
                    ing = ingest_artifacts[ingest_key]
                    artifacts.append(StageArtifact(
                        stage=Stage.INGEST, query_id=query.query_id,
                        fact_id=fact_id, data=dict(ing.data), passed=ing.passed,
                    ))

                # STORE: does the fact survive until NOW?
                stored_now = strategy.readback(
                    fact.day_injected, fact.turn_injected
                )
                fact_survived = (
                    text_contains(stored_now, fact.content)
                    if stored_now else False
                )
                artifacts.append(StageArtifact(
                    stage=Stage.STORE, query_id=query.query_id,
                    fact_id=fact_id,
                    data={"readback_now": stored_now, "fact_survived": fact_survived},
                    passed=fact_survived,
                ))

                # RETRIEVE
                artifacts.append(StageArtifact(
                    stage=Stage.RETRIEVE, query_id=query.query_id,
                    fact_id=fact_id,
                    data={
                        "retrieved_context_snippet": answer[:500],
                        "fact_in_context": fact_in_context,
                    },
                    passed=fact_in_context,
                ))

            return QueryResult(
                query=query, answer=answer, latency_ms=rt_ms,
                trace=trace, artifacts=artifacts, retrieved_context=answer,
            )
        except Exception as e:
            return QueryResult(
                query=query, answer=f"[ERROR: {e}]", latency_ms=0, error=str(e),
            )
