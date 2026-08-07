"""Tests for memory strategies — functional correctness, not eval quality."""

import pytest
from memevals.scenarios.base import ConversationTurn, Fact, FactType
from memevals.memory.sliding_window import SlidingWindowMemory
from memevals.memory.summary_chain import SummaryChainMemory
from memevals.memory.retrieval import RetrievalAugmentedMemory


def make_turn(day: int, idx: int, text: str) -> ConversationTurn:
    return ConversationTurn(day=day, turn_index=idx, speaker="user", text=text)


class TestSlidingWindow:
    def test_respects_window_size(self):
        mem = SlidingWindowMemory(window_size=3)
        for i in range(5):
            mem.update(make_turn(1, i, f"message {i}"))
        result = mem.recall("any query")
        assert "message 2" in result
        assert "message 3" in result
        assert "message 4" in result
        assert "message 0" not in result
        assert "message 1" not in result

    def test_empty_recall(self):
        mem = SlidingWindowMemory(window_size=5)
        result = mem.recall("any query")
        assert "No memory" in result

    def test_reset_clears_buffer(self):
        mem = SlidingWindowMemory(window_size=5)
        mem.update(make_turn(1, 0, "hello"))
        mem.reset()
        result = mem.recall("any query")
        assert "No memory" in result


class TestSummaryChain:
    def test_ingests_turns(self):
        mem = SummaryChainMemory(l0_size=3)
        for i in range(10):
            mem.update(make_turn(1, i, f"message {i}"))
        assert mem.state.total_turns_ingested == 10

    def test_l0_buffer_respected(self):
        mem = SummaryChainMemory(l0_size=3)
        for i in range(8):
            mem.update(make_turn(1, i, f"message {i}"))
        # L0 should not exceed l0_size
        assert len(mem._l0_buffer) <= mem.l0_size

    def test_empty_recall(self):
        mem = SummaryChainMemory(l0_size=5)
        result = mem.recall("any query")
        assert "No memory" in result


class TestRetrievalAugmented:
    def test_stores_all_turns(self):
        mem = RetrievalAugmentedMemory(top_k=3)
        for i in range(10):
            mem.update(make_turn(1, i, f"unique message {i}"))
        assert len(mem._store) == 10

    def test_keyword_search_finds_match(self):
        mem = RetrievalAugmentedMemory(top_k=3)
        mem.update(make_turn(1, 0, "the budget is 120 thousand dollars"))
        mem.update(make_turn(1, 1, "the weather is nice today"))
        mem.update(make_turn(1, 2, "lunch at 12pm"))
        result = mem.recall("budget amount")
        assert "120" in result

    def test_keyword_search_no_match(self):
        mem = RetrievalAugmentedMemory(top_k=3)
        mem.update(make_turn(1, 0, "hello world"))
        result = mem.recall("xyzabc123")
        # No match → empty result (turns exist but none match the query)
        assert "hello" not in result

    def test_reset_clears_store(self):
        mem = RetrievalAugmentedMemory(top_k=3)
        mem.update(make_turn(1, 0, "hello"))
        mem.reset()
        result = mem.recall("hello")
        assert "No memory" in result
