"""
Report generation — turn evaluation results into readable output.

Supports:
- Console output (rich tables)
- Markdown report (for commit to repo / share)
- JSON export (for programmatic consumption)
"""

import json
from dataclasses import dataclass
from typing import Optional

from memevals.eval.metrics import ScenarioEvalReport, EvalResult


class ReportGenerator:
    """Generate evaluation reports in multiple formats."""

    @staticmethod
    def to_markdown(report: ScenarioEvalReport) -> str:
        """Generate a clean markdown report suitable for README or PR."""

        lines = [
            f"# Memory Evaluation: {report.strategy_name}",
            f"",
            f"**Scenario:** `{report.scenario_name}`",
            f"",
            f"## Summary",
            f"",
            f"| Metric | Score |",
            f"|--------|-------|",
            f"| Overall Recall | {report.overall_recall:.1%} |",
            f"| Strict Recall | {report.strict_recall:.1%} |",
            f"| Easy (same-day) | {report.easy_recall:.1%} |",
            f"| Medium (1-3 days) | {report.medium_recall:.1%} |",
            f"| Hard (5+ days) | {report.hard_recall:.1%} |",
            f"| Multi-hop | {report.multi_hop_recall:.1%} |",
            f"| Avg Latency | {report.avg_latency_ms:.0f} ms |",
            f"",
        ]

        if report.errors:
            lines.append("## ⚠️ Errors")
            lines.append("")
            for e in report.errors:
                lines.append(f"- {e}")
            lines.append("")

        lines.append("## Per-Query Results")
        lines.append("")
        lines.append(
            "| Query | Difficulty | Multi-hop | Recall | Strict | Answer (snippet) |"
        )
        lines.append(
            "|-------|-----------|-----------|--------|--------|------------------|"
        )

        for r in report.results:
            snippet = r.answer_snippet.replace("\n", " ").replace("|", "\\|")[:100]
            lines.append(
                f"| {r.query_id} | {r.difficulty} | {r.requires_multi_hop} | "
                f"{r.fact_judgments.recall_rate:.0%} | "
                f"{r.fact_judgments.strict_recall:.0%} | "
                f"{snippet} |"
            )

        # Per-query detail
        lines.append("")
        lines.append("## Query Details")
        lines.append("")
        for r in report.results:
            lines.append(f"### {r.query_id}: {r.query_text}")
            lines.append(f"")
            lines.append(f"- **Difficulty:** {r.difficulty}")
            lines.append(f"- **Multi-hop:** {r.requires_multi_hop}")
            lines.append(f"- **Recall:** {r.fact_judgments.recall_rate:.0%}")
            lines.append(f"- **Latency:** {r.latency_ms:.0f} ms")
            lines.append(f"")
            lines.append(f"**Answer:**")
            lines.append(f"```")
            lines.append(r.answer_snippet[:500])
            lines.append(f"```")
            lines.append(f"")
            if r.fact_judgments.judgments:
                lines.append(f"**Fact Judgments:**")
                for j in r.fact_judgments.judgments:
                    status = "✅" if j.recalled else ("⚠️" if j.partially_recalled else "❌")
                    lines.append(f"- {status} `{j.fact_id}`: {j.fact_content[:100]} — {j.reasoning}")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def to_console(report: ScenarioEvalReport) -> str:
        """Generate a compact console summary (ASCII-safe, no emoji)."""
        bar_width = 30

        def bar(value: float) -> str:
            filled = int(value * bar_width)
            return "#" * filled + "-" * (bar_width - filled)

        lines = [
            f"",
            f"================================================",
            f"  Memory Eval: {report.strategy_name}",
            f"  Scenario:    {report.scenario_name}",
            f"================================================",
            f"  Overall:   {report.overall_recall:5.1%}  {bar(report.overall_recall)}",
            f"  Strict:    {report.strict_recall:5.1%}  {bar(report.strict_recall)}",
            f"  Easy:      {report.easy_recall:5.1%}  {bar(report.easy_recall)}",
            f"  Medium:    {report.medium_recall:5.1%}  {bar(report.medium_recall)}",
            f"  Hard:      {report.hard_recall:5.1%}  {bar(report.hard_recall)}",
            f"  Multi-hop: {report.multi_hop_recall:5.1%}  {bar(report.multi_hop_recall)}",
            f"  Avg Latency: {report.avg_latency_ms:6.0f} ms",
            f"",
        ]

        if report.errors:
            lines.append(f"ERRORS: {len(report.errors)} (see JSON output for details)")
            lines.append("")

        return "\n".join(lines)

    @staticmethod
    def to_json(report: ScenarioEvalReport) -> str:
        """Export full report as JSON for programmatic use."""
        data = {
            "scenario_name": report.scenario_name,
            "strategy_name": report.strategy_name,
            "overall_recall": report.overall_recall,
            "strict_recall": report.strict_recall,
            "easy_recall": report.easy_recall,
            "medium_recall": report.medium_recall,
            "hard_recall": report.hard_recall,
            "multi_hop_recall": report.multi_hop_recall,
            "avg_latency_ms": report.avg_latency_ms,
            "errors": report.errors,
            "results": [
                {
                    "query_id": r.query_id,
                    "query_text": r.query_text,
                    "difficulty": r.difficulty,
                    "requires_multi_hop": r.requires_multi_hop,
                    "recall_rate": r.fact_judgments.recall_rate,
                    "strict_recall": r.fact_judgments.strict_recall,
                    "latency_ms": r.latency_ms,
                    "error": r.error,
                    "judgments": [
                        {
                            "fact_id": j.fact_id,
                            "recalled": j.recalled,
                            "partially_recalled": j.partially_recalled,
                            "confidence": j.confidence,
                            "reasoning": j.reasoning,
                        }
                        for j in r.fact_judgments.judgments
                    ],
                }
                for r in report.results
            ],
        }
        return json.dumps(data, ensure_ascii=False, indent=2)
