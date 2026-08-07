"""
Retrieval-Augmented Memory — store everything, retrieve selectively.

Strategy: store all conversation turns. At recall time, retrieve top-K
most relevant turns via:
- OpenAI embeddings (if API key set) → semantic search
- Chinese-aware keyword overlap (fallback) → fast, offline, decent

Uses text_utils Chinese bigram tokenizer for keyword search, which is
a substantial improvement over naive whitespace split for Chinese text.
"""

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

from memevals.memory.base import BaseMemoryStrategy
from memevals.scenarios.base import ConversationTurn
from memevals.text_utils import _tokenize


@dataclass
class StoredTurn:
    turn: ConversationTurn
    embedding: Optional[np.ndarray] = None


def _get_openai_embedding(text: str, client=None, model: str = "text-embedding-3-small") -> np.ndarray:
    """Get embedding via OpenAI API. Returns None on failure."""
    try:
        if client is None:
            from openai import OpenAI
            client = OpenAI(
                api_key=os.environ.get("OPENAI_API_KEY"),
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            )
        resp = client.embeddings.create(model=model, input=text)
        return np.array(resp.data[0].embedding)
    except Exception:
        return None


class RetrievalAugmentedMemory(BaseMemoryStrategy):
    """Store all turns, retrieve top-K by semantic or keyword similarity."""

    def __init__(
        self,
        top_k: int = 5,
        embed_fn=None,
        use_openai_embed: bool = False,
        embed_model: str = "text-embedding-3-small",
    ):
        suffix = "-openai" if use_openai_embed else "-kw"
        super().__init__(name=f"retrieval-aug-K{top_k}{suffix}")
        self.top_k = top_k
        self._embed = embed_fn
        self._use_openai = use_openai_embed
        self._embed_model = embed_model
        self._openai_client = None
        self._store: list[StoredTurn] = []

    def update(self, turn: ConversationTurn) -> None:
        embedding = None
        if self._use_openai:
            if self._openai_client is None:
                from openai import OpenAI
                self._openai_client = OpenAI(
                    api_key=os.environ.get("OPENAI_API_KEY"),
                    base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                )
            embedding = _get_openai_embedding(turn.text, self._openai_client, self._embed_model)
        elif self._embed:
            try:
                embedding = self._embed(turn.text)
            except Exception:
                pass

        self._store.append(StoredTurn(turn=turn, embedding=embedding))
        self.state.total_turns_ingested += 1

    def readback(self, day: int, turn_index: int) -> Optional[str]:
        for st in self._store:
            t = st.turn
            if t.day == day and t.turn_index == turn_index:
                return f"[Day {t.day} T{t.turn_index}] {t.speaker}: {t.text}"
        return None

    def recall(self, query: str) -> str:
        if not self._store:
            return "[No memory available]"

        if self._has_embeddings():
            results = self._semantic_search(query)
        else:
            results = self._keyword_search(query)

        if not results:
            return "[No matching turns found]"

        lines = []
        for st in results[: self.top_k]:
            t = st.turn
            lines.append(f"[Day {t.day} T{t.turn_index}] {t.speaker}: {t.text}")
        return "\n".join(lines)

    def _has_embeddings(self) -> bool:
        return (
            len(self._store) > 0
            and self._store[0].embedding is not None
        )

    def _semantic_search(self, query: str) -> list[StoredTurn]:
        """Rank by cosine similarity to query embedding."""
        if self._use_openai:
            q_emb = _get_openai_embedding(query, self._openai_client, self._embed_model)
        else:
            q_emb = np.array(self._embed(query))

        if q_emb is None:
            return self._keyword_search(query)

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
        """Chinese-aware keyword overlap using bigram tokenization."""
        query_tokens = set(_tokenize(query))
        if not query_tokens:
            return list(self._store)[:self.top_k]

        scored = []
        for st in self._store:
            text_tokens = set(_tokenize(st.turn.text))
            overlap = len(query_tokens & text_tokens)
            if overlap > 0:
                scored.append((overlap, st))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [st for _, st in scored]

    def reset(self) -> None:
        super().reset()
        self._store.clear()
