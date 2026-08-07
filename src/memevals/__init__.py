"""memevals — Benchmark framework for evaluating long-term memory in AI agents."""

__version__ = "0.2.1"

# Public API — scenario layer
from memevals.scenarios.base import Scenario, ConversationTurn, Fact, Query, FactType
from memevals.scenarios.workday import build_workday_scenario

# Public API — memory strategies
from memevals.memory.base import BaseMemoryStrategy, MemoryState
from memevals.memory.sliding_window import SlidingWindowMemory
from memevals.memory.summary_chain import SummaryChainMemory
from memevals.memory.retrieval import RetrievalAugmentedMemory

# Public API — harness
from memevals.harness import AgentHarness, QueryResult, ScenarioResult

# Public API — evaluation
from memevals.eval.metrics import (
    MemoryEvaluator,
    EvalResult,
    FactJudgment,
    FactJudgments,
    ScenarioEvalReport,
)
from memevals.eval.judge import KeywordJudge, LLMJudge
from memevals.eval.report import ReportGenerator

# Public API — stage diagnosis
from memevals.stages import (
    Stage,
    StageArtifact,
    StageDiagnosis,
    AttributionSummary,
)

# Public API — tracing
from memevals.tracing import Metrics, Span, SpanKind, Trace, TraceLogger

# Public API — utilities
from memevals.text_utils import text_contains, text_contains_detail
from memevals.capacity import (
    CapacityCurve,
    ScalePoint,
    pad_scenario,
    measure_capacity_curve,
)

__all__ = [
    # Scenario
    "Scenario", "ConversationTurn", "Fact", "Query", "FactType",
    "build_workday_scenario",
    # Memory
    "BaseMemoryStrategy", "MemoryState",
    "SlidingWindowMemory", "SummaryChainMemory", "RetrievalAugmentedMemory",
    # Harness
    "AgentHarness", "QueryResult", "ScenarioResult",
    # Eval
    "MemoryEvaluator", "EvalResult", "FactJudgment", "FactJudgments",
    "ScenarioEvalReport",
    "KeywordJudge", "LLMJudge", "ReportGenerator",
    # Stages
    "Stage", "StageArtifact", "StageDiagnosis", "AttributionSummary",
    # Tracing
    "Metrics", "Span", "SpanKind", "Trace", "TraceLogger",
    # Utils
    "text_contains", "text_contains_detail",
    "CapacityCurve", "ScalePoint", "pad_scenario", "measure_capacity_curve",
]
