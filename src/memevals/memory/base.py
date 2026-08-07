"""
Abstract base for pluggable memory strategies.

Every memory strategy must implement:
- update(turn): ingest one conversation turn into memory state.
- recall(query): answer a natural-language question from memory.
- stats(): return current memory footprint (tokens, turns stored, etc.).

This interface is intentionally minimal — the goal is to make it easy to
contribute new strategies without understanding the full framework.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from memevals.scenarios.base import ConversationTurn


@dataclass
class MemoryState:
    """Snapshot of the memory system's internal state.

    Used for persistence, debugging, and cost tracking.
    """

    total_turns_ingested: int = 0
    total_tokens_consumed: int = 0
    estimated_cost_usd: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseMemoryStrategy(ABC):
    """Pluggable memory management strategy.

    Subclass and implement update() and recall(). The framework handles
    the lifecycle — your job is to decide *what to keep* and *how to find it*.
    """

    def __init__(self, name: str = "base"):
        self.name = name
        self.state = MemoryState()

    @abstractmethod
    def update(self, turn: ConversationTurn) -> None:
        """Ingest one conversation turn. Update internal state accordingly.

        This is called for every turn in chronological order. The strategy
        decides whether to keep the full text, compress it, discard it, etc.
        """
        ...

    @abstractmethod
    def recall(self, query: str) -> str:
        """Answer a natural-language query from memory.

        Returns the best available answer given the current memory state.
        Strategies that delegate to an LLM should call out to the model here;
        strategies that don't use an LLM can return a structured summary.
        """
        ...

    def stats(self) -> MemoryState:
        """Return current memory footprint statistics."""
        return self.state

    def reset(self) -> None:
        """Clear all memory state. Called between scenario runs."""
        self.state = MemoryState()
