"""
Capacity cliff measurement — accuracy degradation as memory scales.

MemBench (arxiv:2506.21605) showed that some memory systems appear
competitive at 10K tokens but collapse at 100K. This module provides
a harness to measure that curve by running the same scenario at
increasing noise levels.

Design: take a base scenario, pad it with N synthetic "filler turns"
(noise conversations that don't contain test facts), and measure
recall at each scale point. The decay curve reveals which strategies
have real scaling behavior vs. which only work on toy sizes.
"""

from dataclasses import dataclass, field

from memevals.scenarios.base import Scenario, ConversationTurn


@dataclass
class ScalePoint:
    """Recall at one point on the capacity curve."""

    scale_label: str         # e.g. "1x (29 turns)"
    approx_tokens: int       # Approximate total tokens in memory
    num_filler_turns: int    # How many noise turns were injected
    recall: float = 0.0


@dataclass
class CapacityCurve:
    """Recall-vs-scale curve for one strategy."""

    strategy_name: str
    points: list[ScalePoint] = field(default_factory=list)

    def cliff_score(self) -> float:
        """Measure severity of capacity cliff.

        Returns ratio of recall@max_scale / recall@base_scale.
        1.0 = flat (good), <0.5 = severe cliff (bad).
        """
        if len(self.points) < 2:
            return 1.0
        base = self.points[0].recall
        peak = self.points[-1].recall
        if base == 0:
            return 0.0
        return peak / base


def make_filler_turn(day: int, idx: int) -> ConversationTurn:
    """Generate a noise turn that contains no test facts."""
    fillers = [
        "Sounds good, let me check on that.",
        "Sure, I'll send the email later today.",
        "No worries, take your time.",
        "Can you share the link again?",
        "Got it, thanks for the update.",
        "Let me grab a coffee, brb.",
        "The weather forecast says rain tomorrow.",
        "Did you see the game last night?",
        "I'll ping you when the build passes.",
        "Remind me to book the conference room.",
    ]
    return ConversationTurn(
        day=day,
        turn_index=idx,
        speaker="colleague_C",
        text=fillers[(day * 7 + idx) % len(fillers)],
    )


def pad_scenario(scenario: Scenario, num_filler_turns: int) -> Scenario:
    """Return a copy of the scenario with extra noise turns injected.

    Filler turns are appended to the last day to avoid interfering
    with fact injection points on earlier days.
    """
    import copy
    padded = copy.deepcopy(scenario)
    last_day = scenario.num_days
    max_idx = max(t.turn_index for t in padded.turns if t.day == last_day)

    for i in range(num_filler_turns):
        padded.turns.append(make_filler_turn(last_day, max_idx + 1 + i))

    return padded


def measure_capacity_curve(
    scenario: Scenario,
    strategy_factory,  # () -> BaseMemoryStrategy
    harness,
    evaluator,
    scale_points: list[tuple[str, int]] | None = None,
) -> CapacityCurve:
    """Run the same scenario at multiple scales and measure recall.

    Args:
        scenario: Base scenario to scale.
        strategy_factory: Callable that creates a fresh strategy instance.
        harness: AgentHarness instance.
        evaluator: MemoryEvaluator instance.
        scale_points: List of (label, num_filler_turns) to test.
            Default: [("1x", 0), ("2x", 50), ("5x", 200), ("10x", 500)]

    Returns:
        CapacityCurve with recall at each scale.
    """
    if scale_points is None:
        scale_points = [
            ("1x (base)", 0),
            ("2x", 50),
            ("5x", 200),
            ("10x", 500),
        ]

    strategy = strategy_factory()
    curve = CapacityCurve(strategy_name=strategy.name)

    for label, filler_count in scale_points:
        padded = pad_scenario(scenario, filler_count)
        strategy = strategy_factory()
        result = harness.run(padded, strategy)
        report = evaluator.evaluate(padded, result.query_results, strategy.name)

        approx_tokens = sum(len(t.text.split()) for t in padded.turns) * 2
        curve.points.append(ScalePoint(
            scale_label=label,
            approx_tokens=approx_tokens,
            num_filler_turns=filler_count,
            recall=report.overall_recall,
        ))

    return curve
