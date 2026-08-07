"""
YiZhan adapter for memevals — wraps YiZhan as a pluggable BaseMemoryStrategy.
"""

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import ConversationTurn


class YiZhanMemory(BaseMemoryStrategy):
    """Wraps YiZhan (忆栈) as a memevals memory strategy.

    Maintains a (day, turn_index) → episode_id mapping so that
    readback() correctly locates stored turns — essential for
    accurate stage-level failure diagnosis.
    """

    def __init__(self, yizhan=None, embed: bool = True):
        super().__init__(name="yizhan")
        self._embed = embed
        if yizhan is not None:
            self._yz = yizhan
        else:
            from yizhan.api import YiZhan
            self._yz = YiZhan(db_path=":memory:", auto_embed=embed)
        # Map (day, turn_index) → episode_id for correct readback
        self._turn_map: dict[tuple[int, int], int] = {}

    def update(self, turn: ConversationTurn) -> None:
        speaker = getattr(turn, 'speaker', 'user')
        result = self._yz.ingest(speaker=speaker, text=turn.text)
        self._turn_map[(turn.day, turn.turn_index)] = result.episode.id
        self.state.total_turns_ingested += 1

    def recall(self, query: str) -> str:
        result = self._yz.search(query, top_k=10)
        if not result.episodes:
            return "[No memory available]"
        return result.context

    def readback(self, day: int, turn_index: int) -> str | None:
        """Exact lookup using stored (day, turn_index) → episode mapping."""
        ep_id = self._turn_map.get((day, turn_index))
        if ep_id is None:
            return None
        ep = self._yz.store.get_episode(ep_id)
        if ep is None:
            return None
        return f"[{ep.speaker}] {ep.text}"

    def reset(self) -> None:
        super().reset()
        from yizhan.api import YiZhan
        self._yz = YiZhan(db_path=":memory:", auto_embed=self._embed)
        self._turn_map.clear()
