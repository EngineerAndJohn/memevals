"""Tests for scenario integrity — ensure ground truth is self-consistent."""

import pytest
from memevals.scenarios.workday import build_workday_scenario


def test_scenario_builds_without_error():
    scenario = build_workday_scenario()
    assert scenario.name == "workday-5d"
    assert scenario.num_days == 5
    assert len(scenario.turns) > 0
    assert len(scenario.facts) > 0
    assert len(scenario.queries) > 0


def test_all_query_fact_ids_exist():
    scenario = build_workday_scenario()
    fact_ids = {f.fact_id for f in scenario.facts}
    for q in scenario.queries:
        for fid in q.expected_fact_ids:
            assert fid in fact_ids, (
                f"Query {q.query_id} references fact {fid} which doesn't exist"
            )


def test_turns_are_chronological():
    scenario = build_workday_scenario()
    prev = (0, 0)
    for t in scenario.turns:
        current = (t.day, t.turn_index)
        assert current >= prev, f"Turn order violation at D{t.day}T{t.turn_index}"
        prev = current


def test_facts_have_valid_turn_references():
    scenario = build_workday_scenario()
    turn_keys = {(t.day, t.turn_index) for t in scenario.turns}
    for f in scenario.facts:
        assert (f.day_injected, f.turn_injected) in turn_keys, (
            f"Fact {f.fact_id} references D{f.day_injected}T{f.turn_injected} "
            f"which doesn't exist"
        )
        if f.ref_day is not None:
            assert (f.ref_day, f.ref_turn) in turn_keys, (
                f"Fact {f.fact_id} references ref D{f.ref_day}T{f.ref_turn} "
                f"which doesn't exist"
            )


def test_fact_id_uniqueness():
    scenario = build_workday_scenario()
    ids = [f.fact_id for f in scenario.facts]
    assert len(ids) == len(set(ids)), "Duplicate fact IDs found"


def test_query_id_uniqueness():
    scenario = build_workday_scenario()
    ids = [q.query_id for q in scenario.queries]
    assert len(ids) == len(set(ids)), "Duplicate query IDs found"


def test_turns_have_valid_speakers():
    scenario = build_workday_scenario()
    valid_speakers = {"user", "colleague_A", "colleague_B"}
    for t in scenario.turns:
        assert t.speaker in valid_speakers or "colleague" in t.speaker, (
            f"Unknown speaker '{t.speaker}' at D{t.day}T{t.turn_index}"
        )


def test_difficulty_distribution():
    scenario = build_workday_scenario()
    difficulties = [q.difficulty for q in scenario.queries]
    assert "easy" in difficulties, "No easy queries"
    assert "medium" in difficulties, "No medium queries"
    assert "hard" in difficulties, "No hard queries"


def test_multi_hop_queries_have_multiple_facts():
    scenario = build_workday_scenario()
    for q in scenario.queries:
        if q.requires_multi_hop:
            assert len(q.expected_fact_ids) >= 2, (
                f"Multi-hop query {q.query_id} has only "
                f"{len(q.expected_fact_ids)} expected facts"
            )


def test_each_day_has_turns():
    scenario = build_workday_scenario()
    for day in range(1, scenario.num_days + 1):
        day_turns = [t for t in scenario.turns if t.day == day]
        assert len(day_turns) > 0, f"Day {day} has no turns"
