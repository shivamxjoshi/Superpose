import math

import pytest

from engine import CollapseController, Hypothesis, StateVector


def make_state(count=2, strength=0.8):
    return StateVector(
        [Hypothesis(f"h{index}", f"Hypothesis {index}") for index in range(count)],
        interference_strength=strength,
    )


def test_state_starts_and_remains_normalized():
    state = make_state(3)
    assert sum(state.measure_probabilities().values()) == pytest.approx(1.0)
    state.apply_interference("h1", evidence_weight=0.7, phase=0.0)
    assert sum(state.measure_probabilities().values()) == pytest.approx(1.0)


def test_constructive_interference_increases_target_probability():
    state = make_state()
    initial = state.measure_probabilities()["h0"]
    state.apply_interference("h0", evidence_weight=1.0, phase=0.0)
    assert state.measure_probabilities()["h0"] > initial


def test_destructive_interference_decreases_target_probability():
    state = make_state()
    initial = state.measure_probabilities()["h0"]
    state.apply_interference("h0", evidence_weight=1.0, phase=math.pi)
    assert state.measure_probabilities()["h0"] < initial


def test_entropy_reduces_when_evidence_supports_a_hypothesis():
    state = make_state(3)
    initial = state.shannon_entropy()
    state.apply_interference("h0", evidence_weight=1.0, phase=0.0)
    assert state.shannon_entropy() < initial


def test_contradictory_evidence_does_not_collapse_ambiguous_state():
    state = make_state()
    state.apply_interference("h0", evidence_weight=1.0, phase=0.0)
    state.apply_interference("h1", evidence_weight=1.0, phase=0.0)
    state.apply_interference("h0", evidence_weight=1.0, phase=math.pi)
    state.apply_interference("h1", evidence_weight=1.0, phase=math.pi)

    decision = CollapseController(collapse_threshold=0.9).decide(state)
    assert decision.status == "SUPERPOSITION HELD"
    assert decision.winner is None
    assert decision.decisive_question
    assert decision.probabilities["h0"] == pytest.approx(0.5)
