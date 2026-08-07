"""
Core data model for the Agent Memory Evaluation framework.

Design principle: every scenario produces a deterministic timeline of
conversation turns, each carrying injected ground-truth facts. The evaluation
layer then queries the memory system and compares answers against these facts.
This sidesteps the annotation bottleneck — we *inject* the truth, we don't
have to label it retroactively.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class FactType(str, Enum):
    """Taxonomy of injectable fact types.

    Different fact types stress different aspects of memory:
    - NAME: who someone is (hardest: arbitrary, no semantic anchor)
    - DATE: when something happens (hard: temporal precision matters)
    - NUMBER: a quantitative value (medium: easy to hallucinate nearby values)
    - COMMITMENT: a promise or action item (hard: needs to be actionably recalled)
    - PREFERENCE: subjective taste (medium: changes over time → stale memory risk)
    - RELATION: how two entities connect (hard: multi-hop reasoning required)
    """

    NAME = "name"
    DATE = "date"
    NUMBER = "number"
    COMMITMENT = "commitment"
    PREFERENCE = "preference"
    RELATION = "relation"


@dataclass
class Fact:
    """A single ground-truth fact injected into the conversation timeline.

    Attributes:
        fact_id: Unique identifier within the scenario.
        content: Human-readable statement of the fact.
        fact_type: Category (see FactType).
        day_injected: Which day (1-indexed) the fact first appeared.
        turn_injected: Which turn index within that day.
        ref_day: If this fact is re-referenced later, the day of re-reference.
        ref_turn: Turn index of re-reference.
        related_fact_ids: Other facts this one is semantically linked to
            (used for multi-hop queries).
    """

    fact_id: str
    content: str
    fact_type: FactType
    day_injected: int
    turn_injected: int
    ref_day: Optional[int] = None
    ref_turn: Optional[int] = None
    related_fact_ids: List[str] = field(default_factory=list)


@dataclass
class ConversationTurn:
    """One turn in a conversation timeline.

    Attributes:
        day: 1-indexed day number.
        turn_index: Position within the day's conversation.
        speaker: Who is speaking (e.g. "user", "colleague_A", "system").
        text: The actual utterance.
        facts_injected: Ground-truth facts that can be verified against this turn.
    """

    day: int
    turn_index: int
    speaker: str
    text: str
    facts_injected: List[Fact] = field(default_factory=list)


@dataclass
class Query:
    """A test query posed to the memory system.

    Attributes:
        query_id: Unique identifier.
        query_text: The natural-language question asked of the agent.
        expected_fact_ids: Which facts the correct answer should reference.
        day_asked: Which day the query is posed (determines temporal distance).
        difficulty: "easy" (same-day), "medium" (1-3 days ago), "hard" (5+ days ago
            or cross-referenced).
        requires_multi_hop: Whether answering needs connecting ≥2 facts.
    """

    query_id: str
    query_text: str
    expected_fact_ids: List[str]
    day_asked: int
    difficulty: str = "medium"
    requires_multi_hop: bool = False


@dataclass
class Scenario:
    """A complete evaluation scenario.

    A scenario is a self-contained "world" consisting of:
    - A timeline of conversation turns spanning multiple days.
    - A set of ground-truth facts injected into those turns.
    - A set of test queries with known answers.

    Subclass this to create new scenarios.
    """

    name: str
    description: str
    num_days: int
    turns: List[ConversationTurn] = field(default_factory=list)
    facts: List[Fact] = field(default_factory=list)
    queries: List[Query] = field(default_factory=list)

    def get_turns_for_day(self, day: int) -> List[ConversationTurn]:
        return [t for t in self.turns if t.day == day]

    def get_fact_by_id(self, fact_id: str) -> Optional[Fact]:
        for f in self.facts:
            if f.fact_id == fact_id:
                return f
        return None

    def summary(self) -> str:
        return (
            f"Scenario '{self.name}': {self.num_days} days, "
            f"{len(self.turns)} turns, {len(self.facts)} facts, "
            f"{len(self.queries)} queries"
        )
