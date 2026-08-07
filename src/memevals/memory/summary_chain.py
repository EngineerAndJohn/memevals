"""
Summary Chain Memory — progressive summarization with tiered detail.

Strategy: maintain three tiers of memory:
    L0: Raw turns (last K turns, full detail)
    L1: Daily summaries (one paragraph per day, compressed)
    L2: Weekly summary (one paragraph per week, highly compressed)

When the L0 buffer overflows, the oldest turns are summarized into L1.
When L1 accumulates enough days, they are further compressed into L2.

This is inspired by MemGPT/Letta's hierarchical memory design and
the human cognitive model of short-term → long-term memory consolidation.

Strengths: retains information beyond the window, graceful degradation
    (older info is coarser but not lost), cost-efficient.
Weaknesses: summarization is lossy, no targeted retrieval — you get what
    the summarizer decided was important.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import ConversationTurn


@dataclass
class DailySummary:
    day: int
    summary: str
    turn_count: int


class SummaryChainMemory(BaseMemoryStrategy):
    """Progressive 3-tier summarization memory."""

    def __init__(
        self,
        l0_size: int = 10,
        llm_summarize=None,
    ):
        super().__init__(name=f"summary-chain-L0-{l0_size}")
        self.l0_size = l0_size
        self._l0_buffer: deque[ConversationTurn] = deque()
        self._l1_daily: list[DailySummary] = []
        self._l2_weekly: str = ""
        self._llm = llm_summarize

    def update(self, turn: ConversationTurn) -> None:
        self._l0_buffer.append(turn)
        self.state.total_turns_ingested += 1

        # Overflow: consolidate oldest turns from current day into L1
        if len(self._l0_buffer) > self.l0_size:
            overflow = []
            while self._l0_buffer and len(self._l0_buffer) > self.l0_size:
                overflow.append(self._l0_buffer.popleft())

            if overflow:
                day = overflow[0].day
                raw = "\n".join(
                    f"[T{t.turn_index}] {t.speaker}: {t.text}" for t in overflow
                )
                summary = self._summarize_day(day, raw)
                self._l1_daily.append(DailySummary(day=day, summary=summary, turn_count=len(overflow)))

        # Weekly consolidation: if L1 has > 5 daily summaries, compress to L2
        if len(self._l1_daily) > 5:
            week_raw = "\n---\n".join(
                f"Day {d.day}: {d.summary}" for d in self._l1_daily
            )
            self._l2_weekly = self._summarize_week(week_raw)
            # Keep only the most recent 2 daily summaries after consolidation
            self._l1_daily = self._l1_daily[-2:]

    def readback(self, day: int, turn_index: int) -> str | None:
        """Check if a turn survives in L0 (full), L1 (summarized), or L2 (weekly archive)."""
        # Check L0 first (full detail)
        for turn in self._l0_buffer:
            if turn.day == day and turn.turn_index == turn_index:
                return f"[Day {turn.day} T{turn.turn_index}] {turn.speaker}: {turn.text}"

        # Check L1 (daily summaries — turn info may have been merged)
        for ds in self._l1_daily:
            if ds.day == day:
                return f"[Day {ds.day} summary] {ds.summary}"

        # Check L2 (weekly archive — most compressed)
        if self._l2_weekly:
            return f"[Weekly archive] {self._l2_weekly[:200]}"

        return None

    def recall(self, query: str) -> str:
        sections = []

        # L0: raw recent turns
        if self._l0_buffer:
            lines = [
                f"[Day {t.day} T{t.turn_index}] {t.speaker}: {t.text}"
                for t in self._l0_buffer
            ]
            sections.append("=== Recent (full detail) ===\n" + "\n".join(lines))

        # L1: daily summaries
        if self._l1_daily:
            summaries = "\n".join(
                f"Day {d.day}: {d.summary}" for d in self._l1_daily
            )
            sections.append("=== Earlier this week ===\n" + summaries)

        # L2: weekly archive
        if self._l2_weekly:
            sections.append("=== Earlier weeks ===\n" + self._l2_weekly)

        if not sections:
            return "[No memory available]"

        return "\n\n".join(sections)

    def _summarize_day(self, day: int, raw: str) -> str:
        """Summarize one day's overflow turns.

        Override or inject an LLM call here. The default does extractive
        key-point selection (no LLM dependency).
        """
        if self._llm:
            return self._llm(
                f"Summarize the key information from day {day} in 2-3 sentences. "
                f"Keep all names, dates, numbers, and commitments:\n\n{raw}"
            )
        # Fallback: simple extractive summary (first + last + key sentences)
        lines = raw.split("\n")
        return f"[{len(lines)} turns] " + "; ".join(
            l.split(": ", 1)[-1][:100] for l in lines[:3]
        )

    def _summarize_week(self, raw: str) -> str:
        """Compress multiple daily summaries into a weekly digest."""
        if self._llm:
            return self._llm(
                "Compress these daily summaries into a single paragraph. "
                f"Retain all names, dates, numbers, and action items:\n\n{raw}"
            )
        return f"[Weekly archive: {len(raw)} chars]"

    def reset(self) -> None:
        super().reset()
        self._l0_buffer.clear()
        self._l1_daily.clear()
        self._l2_weekly = ""
