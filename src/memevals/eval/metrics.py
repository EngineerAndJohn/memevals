"""
Evaluation metrics for memory systems with stage-level failure attribution.

Two-level evaluation:
1. Per-fact: did the answer contain this fact? Which stage failed?
2. Attribution: aggregated bottleneck analysis across all queries.
"""

from dataclasses import dataclass, field
from typing import Optional, Protocol

from memevals.scenarios.base import Fact, Query, Scenario
from memevals.harness import QueryResult
from memevals.stages import (
    Stage,
    StageArtifact,
    StageDiagnosis,
    AttributionSummary,
)
from memevals.text_utils import text_contains
from memevals.tracing import EngineMetrics


class Judge(Protocol):
    """Protocol for fact-level judging."""

    def judge(
        self, query: Query, expected_facts: list[Fact], answer: str
    ) -> "FactJudgments":
        ...


@dataclass
class FactJudgment:
    """Judgment for a single expected fact."""

    fact_id: str
    fact_content: str
    recalled: bool
    partially_recalled: bool
    confidence: float
    reasoning: str = ""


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
    """Evaluation result for a single query with stage diagnosis."""

    query_id: str
    query_text: str
    difficulty: str
    requires_multi_hop: bool
    fact_judgments: FactJudgments
    diagnoses: list[StageDiagnosis] = field(default_factory=list)
    answer_snippet: str = ""
    latency_ms: float = 0.0
    error: Optional[str] = None


@dataclass
class ScenarioEvalReport:
    """Aggregated evaluation with failure attribution."""

    scenario_name: str
    strategy_name: str
    results: list[EvalResult]
    attribution: AttributionSummary = field(default_factory=AttributionSummary)
    overall_recall: float = 0.0
    strict_recall: float = 0.0
    easy_recall: float = 0.0
    medium_recall: float = 0.0
    hard_recall: float = 0.0
    multi_hop_recall: float = 0.0
    avg_latency_ms: float = 0.0
    eng_metrics: EngineMetrics = field(default_factory=EngineMetrics)
    errors: list[str] = field(default_factory=list)


class MemoryEvaluator:
    """Evaluate a memory strategy with stage-level failure attribution."""

    def __init__(self, judge: Optional[Judge] = None):
        from memevals.eval.judge import KeywordJudge
        self.judge = judge or KeywordJudge()

    def evaluate(
        self,
        scenario: Scenario,
        query_results: list[QueryResult],
        strategy_name: str,
        eng_metrics: EngineMetrics | None = None,
    ) -> ScenarioEvalReport:
        results: list[EvalResult] = []
        attribution = AttributionSummary()
        errors: list[str] = []

        result_map = {r.query.query_id: r for r in query_results}

        for query in scenario.queries:
            qr = result_map.get(query.query_id)
            if qr is None:
                errors.append(f"Missing result for {query.query_id}")
                continue
            if qr.error:
                errors.append(f"Error on {query.query_id}: {qr.error}")

            expected_facts = [
                f for f in scenario.facts if f.fact_id in query.expected_fact_ids
            ]

            try:
                judgments = self.judge.judge(query, expected_facts, qr.answer)
            except Exception as e:
                errors.append(f"Judge error on {query.query_id}: {e}")
                judgments = FactJudgments(judgments=[])

            # ── Stage diagnosis: for each expected fact, trace the pipeline ──
            diagnoses = self._diagnose(
                query, expected_facts, judgments, qr, scenario
            )

            # Update attribution counters
            for d in diagnoses:
                attribution.total_facts += 1
                if d.final_recalled:
                    attribution.total_recalled += 1
                elif d.final_partial:
                    attribution.total_partial += 1
                else:
                    attribution.total_missed += 1

                d.determine_bottleneck()
                if d.bottleneck == Stage.INGEST:
                    attribution.ingest_failures += 1
                elif d.bottleneck == Stage.STORE:
                    attribution.store_failures += 1
                elif d.bottleneck == Stage.RETRIEVE:
                    attribution.retrieve_failures += 1
                elif d.bottleneck == Stage.GENERATE:
                    attribution.generate_failures += 1
                elif d.bottleneck == Stage.JUDGE:
                    attribution.judge_failures += 1
                elif not d.final_recalled and not d.final_partial:
                    attribution.unassigned += 1

            results.append(EvalResult(
                query_id=query.query_id,
                query_text=query.query_text,
                difficulty=query.difficulty,
                requires_multi_hop=query.requires_multi_hop,
                fact_judgments=judgments,
                diagnoses=diagnoses,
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
            attribution=attribution,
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
            eng_metrics=eng_metrics or EngineMetrics(),
            errors=errors,
        )

    def _diagnose(
        self,
        query: Query,
        expected_facts: list[Fact],
        judgments: FactJudgments,
        qr: QueryResult,
        scenario: Scenario,
    ) -> list[StageDiagnosis]:
        """Build stage-level diagnosis for each expected fact.

        Pipeline: ingest -> store -> retrieve -> generate -> judge.
        Each stage checks whether the fact made it through.
        """
        diagnoses: list[StageDiagnosis] = []

        # Build lookup: fact_id -> StageArtifacts from harness
        artifact_map: dict[str, dict[Stage, StageArtifact]] = {}
        for art in qr.artifacts:
            if art.fact_id not in artifact_map:
                artifact_map[art.fact_id] = {}
            artifact_map[art.fact_id][art.stage] = art

        # Build judgment lookup
        judgment_map = {j.fact_id: j for j in judgments.judgments}

        for fact in expected_facts:
            arts = artifact_map.get(fact.fact_id, {})
            j = judgment_map.get(fact.fact_id)

            # -- INGEST: was the fact stored at write time? --
            ingest_ok = arts.get(Stage.INGEST, StageArtifact(
                Stage.INGEST, query.query_id, fact.fact_id
            )).passed

            # -- STORE: did the fact survive consolidation/decay until now? --
            store_ok = arts.get(Stage.STORE, StageArtifact(
                Stage.STORE, query.query_id, fact.fact_id
            )).passed

            # -- RETRIEVE: did retrieval return context containing the fact? --
            retrieve_ok = arts.get(Stage.RETRIEVE, StageArtifact(
                Stage.RETRIEVE, query.query_id, fact.fact_id
            )).passed

            # -- GENERATE: context had it -> did the answer use it? --
            # For raw-context strategies (no LLM), answer IS context => trivially OK.
            # When a real LLM generates the answer, this detects context->answer gaps.
            fact_in_answer_raw = text_contains(qr.answer, fact.content)
            fact_in_answer_judged = (
                (j.recalled or j.partially_recalled) if j else False
            )
            # Generate OK if either the answer text contains the fact
            # or the judge confirms it was used correctly.
            generate_ok = True
            if retrieve_ok and not fact_in_answer_raw and not fact_in_answer_judged:
                # Context had it but answer didn't -> LLM dropped it
                generate_ok = False

            # -- JUDGE: is the judge verdict consistent with the answer? --
            judge_ok = True
            if j:
                # False negative: answer has the fact but judge missed it
                if fact_in_answer_raw and not j.recalled and not j.partially_recalled:
                    judge_ok = False
                # False positive: answer doesn't have the fact but judge marked it recalled
                if not fact_in_answer_raw and (j.recalled or j.partially_recalled):
                    judge_ok = False

            # Build human-readable diagnosis detail
            detail_parts = []
            if not ingest_ok:
                detail_parts.append(
                    "INGEST: turn text was lost at write time — "
                    "memory strategy didn't persist this turn"
                )
            if ingest_ok and not store_ok:
                detail_parts.append(
                    "STORE: fact was ingested but lost during consolidation/decay — "
                    "summary compression or eviction removed it"
                )
            if store_ok and not retrieve_ok:
                detail_parts.append(
                    "RETRIEVE: fact survives in memory but retrieval query didn't find it — "
                    "search/embedding/ranking gap"
                )
            if retrieve_ok and not generate_ok:
                detail_parts.append(
                    "GENERATE: context contained the fact but the answer didn't use it — "
                    "LLM reasoning or prompt formatting gap"
                )
            if generate_ok and not judge_ok:
                detail_parts.append(
                    "JUDGE: answer content and judge verdict disagree — "
                    "possible judge false positive/negative"
                )

            d = StageDiagnosis(
                fact_id=fact.fact_id,
                fact_content=fact.content,
                final_recalled=j.recalled if j else False,
                final_partial=j.partially_recalled if j else False,
                ingest_ok=ingest_ok,
                store_ok=store_ok,
                retrieve_ok=retrieve_ok,
                generate_ok=generate_ok,
                judge_ok=judge_ok,
                artifacts=list(arts.values()),
                detail="; ".join(detail_parts) if detail_parts else "All stages OK",
            )
            d.determine_bottleneck()
            diagnoses.append(d)

        return diagnoses
