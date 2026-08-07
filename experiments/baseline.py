"""
Baseline comparison: memory strategies on the 5-day workday scenario.

Usage:
    python experiments/baseline.py
    python experiments/baseline.py --capacity     # also measure capacity cliffs
    python experiments/baseline.py --openai-embed  # use OpenAI embeddings
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from memevals.scenarios.workday import build_workday_scenario
from memevals.memory.sliding_window import SlidingWindowMemory
from memevals.memory.summary_chain import SummaryChainMemory
from memevals.memory.retrieval import RetrievalAugmentedMemory
from memevals.memory.yizhan_adapter import YiZhanMemory
from memevals.harness import AgentHarness
from memevals.eval.metrics import MemoryEvaluator
from memevals.eval.judge import KeywordJudge
from memevals.eval.report import ReportGenerator
from memevals.capacity import measure_capacity_curve


def main():
    parser = argparse.ArgumentParser(description="Run baseline memory evaluation")
    parser.add_argument(
        "--output", default="experiments/output/",
        help="Output directory for reports"
    )
    parser.add_argument(
        "--capacity", action="store_true",
        help="Also measure capacity cliffs at 1x/2x/5x/10x scale"
    )
    parser.add_argument(
        "--openai-embed", action="store_true",
        help="Use OpenAI embeddings for retrieval-augmented strategy"
    )
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # -- Build scenario --
    scenario = build_workday_scenario()
    print(f"[Scenario] {scenario.summary()}")

    # -- Define strategies --
    strategies = [
        SlidingWindowMemory(window_size=10),
        SlidingWindowMemory(window_size=30),
        SummaryChainMemory(l0_size=10),
        RetrievalAugmentedMemory(top_k=5),
        RetrievalAugmentedMemory(top_k=10),
        YiZhanMemory(),
    ]

    # Add OpenAI-embedding variant if requested and API key is set
    if args.openai_embed and os.environ.get("OPENAI_API_KEY"):
        strategies.append(
            RetrievalAugmentedMemory(top_k=5, use_openai_embed=True)
        )

    # -- Run evaluation --
    harness = AgentHarness()
    judge = KeywordJudge()
    evaluator = MemoryEvaluator(judge=judge)

    all_reports = []

    for strategy in strategies:
        print(f"\n[Evaluating] {strategy.name}...")

        result = harness.run(scenario, strategy)
        report = evaluator.evaluate(
            scenario, result.query_results, strategy.name,
            eng_metrics=result.metrics.engine_metrics(),
        )
        all_reports.append(report)

        print(ReportGenerator.to_console(report))

        md_path = os.path.join(args.output, f"{strategy.name}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(ReportGenerator.to_markdown(report))
        print(f"   Report saved: {md_path}")

    # -- Capacity cliff (optional) --
    capacity_curves = []
    if args.capacity:
        print(f"\n[Capacity Cliff Measurement]")
        # Only measure for the most interesting strategies
        for strat in [SlidingWindowMemory(window_size=30), SummaryChainMemory(l0_size=10)]:
            curve = measure_capacity_curve(
                scenario,
                strategy_factory=lambda s=strat: type(s)(
                    **{k: v for k, v in s.__dict__.items()
                       if k in ("window_size", "l0_size", "top_k") and not k.startswith("_")}
                ) if hasattr(s, 'window_size') or hasattr(s, 'l0_size') else SlidingWindowMemory(window_size=30),
                harness=AgentHarness(),
                evaluator=MemoryEvaluator(judge=KeywordJudge()),
            )
            capacity_curves.append(curve)
            print(f"  {curve.strategy_name}:")
            for pt in curve.points:
                print(f"    {pt.scale_label}: recall={pt.recall:.1%}  (~{pt.approx_tokens:,} tokens)")
            print(f"    Cliff score: {curve.cliff_score():.2f}")

    # -- Comparative summary --
    print("\n" + "=" * 70)
    print("COMPARATIVE SUMMARY")
    print("=" * 70)
    header = f"{'Strategy':<28} {'Overall':>8} {'Easy':>8} {'Med':>8} {'Hard':>8} {'MultiHop':>9} {'WT':>7} {'RT':>7}"
    print(header)
    print("-" * 70)
    for r in all_reports:
        em = r.eng_metrics
        print(
            f"{r.strategy_name:<28} "
            f"{r.overall_recall:>7.1%} "
            f"{r.easy_recall:>7.1%} "
            f"{r.medium_recall:>7.1%} "
            f"{r.hard_recall:>7.1%} "
            f"{r.multi_hop_recall:>8.1%} "
            f"{em.wt_mean_ms:>6.1f} "
            f"{em.rt_mean_ms:>6.1f}"
        )

    # Save comparison JSON
    comparison = {
        "scenario": scenario.name,
        "results": [
            {
                "strategy": r.strategy_name,
                "overall_recall": r.overall_recall,
                "strict_recall": r.strict_recall,
                "easy_recall": r.easy_recall,
                "medium_recall": r.medium_recall,
                "hard_recall": r.hard_recall,
                "multi_hop_recall": r.multi_hop_recall,
                "avg_latency_ms": r.avg_latency_ms,
                "wt_mean_ms": r.eng_metrics.wt_mean_ms,
                "rt_mean_ms": r.eng_metrics.rt_mean_ms,
                "primary_bottleneck": r.attribution.primary_bottleneck()[0],
            }
            for r in all_reports
        ],
    }
    if capacity_curves:
        comparison["capacity"] = [
            {
                "strategy": c.strategy_name,
                "cliff_score": c.cliff_score(),
                "points": [
                    {"label": p.scale_label, "tokens": p.approx_tokens, "recall": p.recall}
                    for p in c.points
                ],
            }
            for c in capacity_curves
        ]

    comparison_path = os.path.join(args.output, "comparison.json")
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"\nComparison JSON saved: {comparison_path}")


if __name__ == "__main__":
    main()
