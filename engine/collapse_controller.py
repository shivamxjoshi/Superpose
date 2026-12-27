"""Threshold-based decision between collapse and continued superposition."""

from __future__ import annotations

from dataclasses import dataclass

from .state_vector import StateVector


@dataclass(frozen=True)
class Decision:
    status: str
    probabilities: dict[str, float]
    entropy: float
    winner: str | None = None
    top_hypotheses: tuple[str, ...] = ()
    decisive_question: str | None = None


class CollapseController:
    def __init__(self, collapse_threshold: float = 0.75) -> None:
        if not 0 < collapse_threshold <= 1:
            raise ValueError("collapse_threshold must be in (0, 1].")
        self.collapse_threshold = collapse_threshold

    def decide(self, state: StateVector) -> Decision:
        probabilities = state.measure_probabilities()
        ranked = sorted(probabilities, key=probabilities.get, reverse=True)
        winner = ranked[0]
        entropy = state.shannon_entropy()
        if probabilities[winner] >= self.collapse_threshold:
            return Decision(
                status="COLLAPSED",
                probabilities=probabilities,
                entropy=entropy,
                winner=winner,
            )

        contenders = tuple(ranked[:2])
        by_id = {hypothesis.id: hypothesis for hypothesis in state.hypotheses}
        question = next(
            (
                by_id[hypothesis_id].decisive_question
                for hypothesis_id in contenders
                if by_id[hypothesis_id].decisive_question
            ),
            None,
        )
        if question is None and len(contenders) == 2:
            first, second = (by_id[item].text for item in contenders)
            question = f"What observation would distinguish “{first}” from “{second}”?"
        elif question is None:
            question = f"What evidence would confirm or disconfirm “{by_id[winner].text}”?"

        return Decision(
            status="SUPERPOSITION HELD",
            probabilities=probabilities,
            entropy=entropy,
            top_hypotheses=contenders,
            decisive_question=question,
        )
