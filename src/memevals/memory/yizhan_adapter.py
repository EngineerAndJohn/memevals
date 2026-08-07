"""
YiZhan adapter for memevals — wraps YiZhan as a pluggable BaseMemoryStrategy.

This lets YiZhan be evaluated against sliding-window, summary-chain,
and retrieval-augmented baselines on the same scenarios.
"""

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import ConversationTurn


class YiZhanMemory(BaseMemoryStrategy):
    """Wraps YiZhan (忆栈) as a memevals memory strategy."""

    def __init__(self, yizhan=None, embed: bool = True):
        super().__init__(name="yizhan")
        self._embed = embed
        if yizhan is not None:
            self._yz = yizhan
        else:
            from yizhan.api import YiZhan
            self._yz = YiZhan(db_path=":memory:", auto_embed=embed)

    def update(self, turn: ConversationTurn) -> None:
        """Ingest one conversation turn. speaker + text → YiZhan."""
        speaker = getattr(turn, 'speaker', 'user')
        self._yz.ingest(speaker=speaker, text=turn.text)
        self.state.total_turns_ingested += 1

    def recall(self, query: str) -> str:
        """Search YiZhan memory for query-relevant context."""
        result = self._yz.search(query, top_k=10)
        if not result.episodes:
            return "[No memory available]"
        return result.context

    def readback(self, day: int, turn_index: int) -> str | None:
        """YiZhan stores all turns — try to retrieve by approximate ID."""
        # YiZhan uses auto-increment IDs, turns are stored in order
        eps = self._yz.store.get_all_episodes()
        # Map memevals day/turn to approximate episode ID
        # Since ingestion is sequential, episode ID = ingestion order
        for i, ep in enumerate(eps):
            if i == (day - 1) * 10 + turn_index:
                return f"[{ep.speaker}] {ep.text}"
        # Fallback: search by approximate position
        idx = (day - 1) * 10 + turn_index
        if idx < len(eps):
            ep = eps[idx]
            return f"[{ep.speaker}] {ep.text}"
        return None

    def reset(self) -> None:
        super().reset()
        from yizhan.api import YiZhan
        self._yz = YiZhan(db_path=":memory:", auto_embed=self._embed)
