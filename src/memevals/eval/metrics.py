"""
Evaluation metrics for memory systems.

We evaluate at two levels:
1. Per-fact: did the answer contain this specific ground-truth fact?
   (FactJudgment)
2. Per-query: across all expected facts, what fraction were recalled?
   (EvalResult)

The evaluator is judge-agnostic — you can plug in an LLM judge, a keyword
overlap judge, or anything implementing the Judge interface.
"""

from dataclasses import dataclass, field
from typing import Optional, Protocol

from memevals.scenarios.base import Fact, Query, Scenario
from memevals.harness import QueryResult


class Judge(Protocol):
    """Protocol for fact-level judging.

    Given a query, its expected facts, and the agent's answer,
    return a judgment for each expected fact.
    """

    def judge(
        self, query: Query, expected_facts: list[Fact], answer: str
    ) -> "FactJudgments":
        ...


@dataclass
class FactJudgment:
    """Judgment for a single expected fact."""

    fact_id: str
    fact_content: str
    recalled: bool          # Is the fact present in the answer?
    partially_recalled: bool  # Is the gist there but details wrong?
    confidence: float       # Judge's confidence (0-1)
    reasoning: str = ""     # Judge's explanation


@dataclass
class FactJudgments:
    judgments: list[FactJudgment]

    @property
    def recall_rate(self) -> float:
        if not self.judgments:
            return 0.0
        full = sum(1 for j in self.judgments if j.recalled)
        partial = sum(1 for j in self.judgments if j.partially_recalled)
        return (full + 0.5 * partial) / len(self.judgments)

    @property
    def strict_recall(self) -> float:
        if not self.judgments:
            return 0.0
        return sum(1 for j in self.judgments if j.recalled) / len(self.judgments)


@dataclass
class EvalResult:
    """Evaluation result for a single query."""

    query_id: str
    query_text: str
    difficulty: str
    requires_multi_hop: bool
    fact_judgments: FactJudgments
    answer_snippet: str  # First 200 chars of agent answer
    latency_ms: float
    error: Optional[str] = None


@dataclass
class ScenarioEvalReport:
    """Aggregated evaluation across all queries in a scenario."""

    scenario_name: str
    strategy_name: str
    results: list[EvalResult]
    overall_recall: float
    strict_recall: float
    easy_recall: float
    medium_recall: float
    hard_recall: float
    multi_hop_recall: float
    avg_latency_ms: float
    errors: list[str] = field(default_factory=list)


class MemoryEvaluator:
    """Evaluate a memory strategy's responses against ground-truth facts."""

    def __init__(self, judge: Optional[Judge] = None):
        self.judge = judge or KeywordJudge()

    def evaluate(
        self,
        scenario: Scenario,
        query_results: list[QueryResult],
        strategy_name: str,
    ) -> ScenarioEvalReport:
        """Evaluate all query results against the scenario's ground truth."""
        results: list[EvalResult] = []
        errors: list[str] = []

        # Build lookup: query_id → QueryResult
        result_map = {r.query.query_id: r for r in query_results}

        for query in scenario.queries:
            qr = result_map.get(query.query_id)
            if qr is None:
                errors.append(f"Missing result for {query.query_id}")
                continue
            if qr.error:
                errors.append(f"Error on {query.query_id}: {qr.error}")

            # Get the expected facts
            expected_facts = [
                f for f in scenario.facts if f.fact_id in query.expected_fact_ids
            ]

            # Judge
            try:
                judgments = self.judge.judge(query, expected_facts, qr.answer)
            except Exception as e:
                errors.append(f"Judge error on {query.query_id}: {e}")
                judgments = FactJudgments(judgments=[])

            results.append(EvalResult(
                query_id=query.query_id,
                query_text=query.query_text,
                difficulty=query.difficulty,
                requires_multi_hop=query.requires_multi_hop,
                fact_judgments=judgments,
                answer_snippet=qr.answer[:200],
                latency_ms=qr.latency_ms,
                error=qr.error,
            ))

        # Aggregate by difficulty
        easy = [r for r in results if r.difficulty == "easy"]
        medium = [r for r in results if r.difficulty == "medium"]
        hard = [r for r in results if r.difficulty == "hard"]
        multi_hop = [r for r in results if r.requires_multi_hop]

        def avg_recall(subset: list[EvalResult]) -> float:
            if not subset:
                return 0.0
            return sum(r.fact_judgments.recall_rate for r in subset) / len(subset)

        all_latencies = [r.latency_ms for r in results if r.latency_ms > 0]

        return ScenarioEvalReport(
            scenario_name=scenario.name,
            strategy_name=strategy_name,
            results=results,
            overall_recall=avg_recall(results),
            strict_recall=(
                sum(r.fact_judgments.strict_recall for r in results) / len(results)
                if results else 0.0
            ),
            easy_recall=avg_recall(easy),
            medium_recall=avg_recall(medium),
            hard_recall=avg_recall(hard),
            multi_hop_recall=avg_recall(multi_hop),
            avg_latency_ms=sum(all_latencies) / len(all_latencies) if all_latencies else 0,
            errors=errors,
        )
