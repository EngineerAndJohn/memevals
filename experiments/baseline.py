"""
Baseline comparison: three memory strategies on the 5-day workday scenario.

This is the first experiment every new contributor should run. It establishes
the performance floor (sliding window) and shows how much each strategy
improves on long-term and multi-hop recall.

Usage:
    python experiments/baseline.py
    python experiments/baseline.py --output experiments/output/
"""

import argparse
import os
import sys

# Allow running from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from memevals.scenarios.workday import build_workday_scenario
from memevals.memory.sliding_window import SlidingWindowMemory
from memevals.memory.summary_chain import SummaryChainMemory
from memevals.memory.retrieval import RetrievalAugmentedMemory
from memevals.harness import AgentHarness
from memevals.eval.metrics import MemoryEvaluator
from memevals.eval.judge import KeywordJudge
from memevals.eval.report import ReportGenerator


def main():
    parser = argparse.ArgumentParser(description="Run baseline memory evaluation")
    parser.add_argument(
        "--output", default="experiments/output/",
        help="Output directory for reports"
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
    ]

    # -- Run evaluation --
    harness = AgentHarness()
    judge = KeywordJudge()
    evaluator = MemoryEvaluator(judge=judge)

    all_reports = []

    for strategy in strategies:
        print(f"\n[Evaluating] {strategy.name}...")

        # Run scenario
        result = harness.run(scenario, strategy)

        # Evaluate (pass engineering metrics through)
        report = evaluator.evaluate(
            scenario, result.query_results, strategy.name,
            eng_metrics=result.metrics.summary(),
        )
        all_reports.append(report)

        # Print console summary
        print(ReportGenerator.to_console(report))

        # Save markdown
        md_path = os.path.join(args.output, f"{strategy.name}.md")
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(ReportGenerator.to_markdown(report))
        print(f"   Report saved: {md_path}")

    # -- Comparative summary --
    print("\n" + "=" * 70)
    print("COMPARATIVE SUMMARY")
    print("=" * 70)
    print(f"{'Strategy':<28} {'Overall':>8} {'Easy':>8} {'Med':>8} {'Hard':>8} {'MultiHop':>9} {'Lat(ms)':>8}")
    print("-" * 70)
    for r in all_reports:
        print(
            f"{r.strategy_name:<28} "
            f"{r.overall_recall:>7.1%} "
            f"{r.easy_recall:>7.1%} "
            f"{r.medium_recall:>7.1%} "
            f"{r.hard_recall:>7.1%} "
            f"{r.multi_hop_recall:>8.1%} "
            f"{r.avg_latency_ms:>7.0f}"
        )

    # Save comparison JSON
    import json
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
            }
            for r in all_reports
        ]
    }
    comparison_path = os.path.join(args.output, "comparison.json")
    with open(comparison_path, "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    print(f"\nComparison JSON saved: {comparison_path}")


if __name__ == "__main__":
    main()
