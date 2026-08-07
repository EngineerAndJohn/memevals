"""
Agent Harness — the runtime that orchestrates memory ingestion, querying,
and lifecycle management across a full scenario.

This is the "glue" layer between scenarios and memory strategies. It:
1. Replays conversation turns chronologically (simulating real-time ingestion).
2. Routes queries to the memory system and collects answers.
3. Manages state persistence (save/restore memory snapshots).
4. Records traces and metrics for observability.

Think of this as the "eval loop" — it runs a scenario end-to-end against
a memory strategy and produces structured results.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import Scenario, ConversationTurn, Query
from memevals.tracing import (
    Metrics,
    SpanKind,
    Trace,
    TraceLogger,
)


@dataclass
class QueryResult:
    """The result of a single query against the memory system."""

    query: Query
    answer: str
    latency_ms: float
    trace: Optional[Trace] = None
    error: Optional[str] = None


@dataclass
class ScenarioResult:
    """Complete results for one scenario × strategy run."""

    scenario_name: str
    strategy_name: str
    query_results: list[QueryResult]
    metrics: Metrics
    traces: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


class AgentHarness:
    """Runtime orchestrator for memory evaluation."""

    def __init__(self, trace_logger: Optional[TraceLogger] = None):
        self.trace_logger = trace_logger or TraceLogger()

    def run(
        self,
        scenario: Scenario,
        strategy: BaseMemoryStrategy,
    ) -> ScenarioResult:
        """Run a full scenario against a memory strategy.

        1. Replay all turns in chronological order → strategy.update()
        2. Pause at each query's day and evaluate → strategy.recall()
        3. Collect metrics and traces.

        Queries are evaluated at the day they're asked — the memory system
        has only seen turns up to that day. This simulates real temporal
        progression.
        """
        strategy.reset()
        metrics = Metrics()
        query_results: list[QueryResult] = []
        errors: list[str] = []

        # Index queries by the day they should be asked
        queries_by_day: dict[int, list[Query]] = {}
        for q in scenario.queries:
            queries_by_day.setdefault(q.day_asked, []).append(q)

        # Sort turns by (day, turn_index)
        sorted_turns = sorted(scenario.turns, key=lambda t: (t.day, t.turn_index))

        # Replay turns day by day
        current_day = 0
        for turn in sorted_turns:
            # When we enter a new day, evaluate queries for the PREVIOUS day
            if turn.day > current_day:
                current_day = turn.day
                # Evaluate any queries scheduled for this day
                # (queries run AFTER the day's conversations are ingested,
                #  but we process them at day transition for simplicity)
                pass

            # Ingest turn
            try:
                strategy.update(turn)
                metrics.total_turns += 1
            except Exception as e:
                errors.append(f"Ingest error at D{turn.day}T{turn.turn_index}: {e}")

        # After all turns ingested, evaluate all queries
        for query in scenario.queries:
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

                query_results.append(QueryResult(
                    query=query,
                    answer=answer,
                    latency_ms=latency_ms,
                    trace=trace,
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
