"""Tests for stage-level failure diagnosis."""

import pytest
from memevals.stages import (
    Stage,
    StageArtifact,
    StageDiagnosis,
    AttributionSummary,
)
from memevals.scenarios.workday import build_workday_scenario
from memevals.memory.sliding_window import SlidingWindowMemory
from memevals.harness import AgentHarness
from memevals.eval.metrics import MemoryEvaluator
from memevals.eval.judge import KeywordJudge


class TestStageDiagnosis:
    def test_determine_bottleneck_ingest(self):
        d = StageDiagnosis(
            fact_id="F1", fact_content="test fact",
            final_recalled=False, final_partial=False,
            ingest_ok=False,  # ingest failed
            store_ok=True, retrieve_ok=True, generate_ok=True, judge_ok=True,
        )
        assert d.determine_bottleneck() == Stage.INGEST

    def test_determine_bottleneck_retrieve(self):
        d = StageDiagnosis(
            fact_id="F1", fact_content="test fact",
            final_recalled=False, final_partial=False,
            ingest_ok=True, store_ok=True,
            retrieve_ok=False,  # retrieve failed
            generate_ok=True, judge_ok=True,
        )
        assert d.determine_bottleneck() == Stage.RETRIEVE

    def test_determine_bottleneck_none_when_all_ok(self):
        d = StageDiagnosis(
            fact_id="F1", fact_content="test fact",
            final_recalled=True, final_partial=False,
            ingest_ok=True, store_ok=True,
            retrieve_ok=True, generate_ok=True, judge_ok=True,
        )
        assert d.determine_bottleneck() is None

    def test_determine_bottleneck_generate(self):
        d = StageDiagnosis(
            fact_id="F1", fact_content="test fact",
            final_recalled=False, final_partial=False,
            ingest_ok=True, store_ok=True, retrieve_ok=True,
            generate_ok=False,  # context had it but answer didn't
            judge_ok=True,
        )
        assert d.determine_bottleneck() == Stage.GENERATE

    def test_bottleneck_stops_at_first_failure(self):
        """If both ingest and retrieve fail, bottleneck should be ingest (first in pipeline)."""
        d = StageDiagnosis(
            fact_id="F1", fact_content="test fact",
            final_recalled=False, final_partial=False,
            ingest_ok=False, store_ok=False,
            retrieve_ok=False, generate_ok=False, judge_ok=True,
        )
        assert d.determine_bottleneck() == Stage.INGEST


class TestAttributionSummary:
    def test_primary_bottleneck(self):
        s = AttributionSummary(
            total_facts=10, total_missed=5,
            ingest_failures=1, store_failures=1,
            retrieve_failures=3, generate_failures=0, judge_failures=0,
        )
        stage, pct = s.primary_bottleneck()
        assert stage == "retrieve"
        assert pct == 0.6  # 3/5

    def test_no_failures(self):
        s = AttributionSummary(total_facts=10, total_recalled=10)
        stage, pct = s.primary_bottleneck()
        assert stage == "none"
        assert pct == 0.0


class TestFullPipelineWithDiagnosis:
    """End-to-end test: scenario -> harness -> eval -> diagnoses present."""

    def test_eval_produces_diagnoses(self):
        scenario = build_workday_scenario()
        strategy = SlidingWindowMemory(window_size=30)
        harness = AgentHarness()
        evaluator = MemoryEvaluator(judge=KeywordJudge())

        result = harness.run(scenario, strategy)
        report = evaluator.evaluate(scenario, result.query_results, strategy.name)

        # Every EvalResult should have diagnoses for its expected facts
        for r in report.results:
            assert len(r.diagnoses) > 0, f"No diagnoses for {r.query_id}"
            for d in r.diagnoses:
                # Every diagnosis should have a bottleneck or be all-OK
                d.determine_bottleneck()
                # At minimum, fact_id and content should be present
                assert d.fact_id
                assert d.fact_content

    def test_attribution_is_populated(self):
        scenario = build_workday_scenario()
        strategy = SlidingWindowMemory(window_size=10)
        harness = AgentHarness()
        evaluator = MemoryEvaluator(judge=KeywordJudge())

        result = harness.run(scenario, strategy)
        report = evaluator.evaluate(scenario, result.query_results, strategy.name)

        attr = report.attribution
        assert attr.total_facts > 0
        assert attr.total_facts == attr.total_recalled + attr.total_partial + attr.total_missed
        # With window=10, we expect some failures
        assert attr.total_failures > 0
        # Primary bottleneck should be identified
        stage, _ = attr.primary_bottleneck()
        assert stage in ("ingest", "store", "retrieve", "generate", "judge", "none")
