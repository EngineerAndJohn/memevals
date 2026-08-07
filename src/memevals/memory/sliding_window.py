"""
Sliding Window Memory — the simplest possible baseline.

Strategy: keep the last N conversation turns in full text. When the window
overflows, drop the oldest turns. No summarization, no retrieval, no
compression. This is the "naive" baseline that every other strategy should
beat on long-term recall.

Strengths: zero information loss within the window, no LLM cost.
Weaknesses: catastrophic forgetting beyond the window, O(window_size) cost
    for every recall, no compression.
"""

from collections import deque

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import ConversationTurn


class SlidingWindowMemory(BaseMemoryStrategy):
    """Keep only the most recent `window_size` turns in full text."""

    def __init__(self, window_size: int = 20):
        super().__init__(name=f"sliding-window-{window_size}")
        self.window_size = window_size
        self._buffer: deque[ConversationTurn] = deque(maxlen=window_size)

    def update(self, turn: ConversationTurn) -> None:
        self._buffer.append(turn)
        self.state.total_turns_ingested += 1

    def readback(self, day: int, turn_index: int) -> str | None:
        """Check if a turn is still in the sliding window."""
        for turn in self._buffer:
            if turn.day == day and turn.turn_index == turn_index:
                return f"[Day {turn.day}, Turn {turn.turn_index}] {turn.speaker}: {turn.text}"
        return None

    def recall(self, query: str) -> str:
        """Return the full text of buffered turns as context.

        In a real deployment you'd pass this context + query to an LLM.
        Here we return the raw buffer so the eval layer can measure
        whether the *correct information is even present*.
        """
        if not self._buffer:
            return "[No memory available]"

        lines = []
        for turn in self._buffer:
            lines.append(f"[Day {turn.day}, Turn {turn.turn_index}] {turn.speaker}: {turn.text}")
        return "\n".join(lines)

    def reset(self) -> None:
        super().reset()
        self._buffer.clear()
