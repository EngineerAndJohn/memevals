"""
Retrieval-Augmented Memory — store everything, retrieve selectively.

Strategy: store all conversation turns in a vector database (or in-memory
embedding store). At recall time, embed the query and retrieve the top-K
most semantically similar turns as context.

This is the most common pattern in production agent systems (RAG-like)
and should outperform sliding window on long-term recall while being
more precise than summary chain for targeted fact lookup.

Strengths: semantic retrieval finds relevant turns regardless of age,
    no information loss from summarization.
Weaknesses: embedding cost, retrieval quality depends on embedding model,
    still needs an LLM to synthesize answer from retrieved context.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import ConversationTurn


@dataclass
class StoredTurn:
    turn: ConversationTurn
    embedding: Optional[np.ndarray] = None


class RetrievalAugmentedMemory(BaseMemoryStrategy):
    """Store all turns, retrieve top-K by semantic similarity at query time."""

    def __init__(
        self,
        top_k: int = 5,
        embed_fn=None,
    ):
        super().__init__(name=f"retrieval-aug-K{top_k}")
        self.top_k = top_k
        self._embed = embed_fn
        self._store: list[StoredTurn] = []

    def update(self, turn: ConversationTurn) -> None:
        embedding = None
        if self._embed:
            try:
                embedding = self._embed(turn.text)
            except Exception:
                pass
        self._store.append(StoredTurn(turn=turn, embedding=embedding))
        self.state.total_turns_ingested += 1

    def readback(self, day: int, turn_index: int) -> str | None:
        """Check if a turn is still in the full store."""
        for st in self._store:
            t = st.turn
            if t.day == day and t.turn_index == turn_index:
                return f"[Day {t.day} T{t.turn_index}] {t.speaker}: {t.text}"
        return None

    def recall(self, query: str) -> str:
        if not self._store:
            return "[No memory available]"

        if self._embed and self._store[0].embedding is not None:
            results = self._semantic_search(query)
        else:
            results = self._keyword_search(query)

        lines = []
        for st in results[: self.top_k]:
            t = st.turn
            lines.append(f"[Day {t.day} T{t.turn_index}] {t.speaker}: {t.text}")
        return "\n".join(lines)

    def _semantic_search(self, query: str) -> list[StoredTurn]:
        """Rank stored turns by cosine similarity to query embedding."""
        q_emb = np.array(self._embed(query))
        scored = []
        for st in self._store:
            if st.embedding is not None:
                sim = np.dot(q_emb, st.embedding) / (
                    np.linalg.norm(q_emb) * np.linalg.norm(st.embedding) + 1e-8
                )
                scored.append((sim, st))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [st for _, st in scored]

    def _keyword_search(self, query: str) -> list[StoredTurn]:
        """Fallback: simple keyword overlap scoring (no embeddings needed)."""
        query_words = set(query.lower().split())
        scored = []
        for st in self._store:
            text_words = set(st.turn.text.lower().split())
            overlap = len(query_words & text_words)
            if overlap > 0:
                scored.append((overlap, st))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [st for _, st in scored]

    def reset(self) -> None:
        super().reset()
        self._store.clear()
