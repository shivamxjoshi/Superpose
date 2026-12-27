"""A normalized complex-amplitude state for competing hypotheses."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hypothesis:
    """A candidate explanation and an optional question to resolve it."""

    id: str
    text: str
    decisive_question: str | None = None


class StateVector:
    """Track hypotheses using normalized complex probability amplitudes."""

    def __init__(
        self,
        hypotheses: Iterable[Hypothesis | str],
        interference_strength: float = 0.8,
        max_hypotheses: int = 12,
    ) -> None:
        normalized: list[Hypothesis] = []
        for item in hypotheses:
            if isinstance(item, Hypothesis):
                normalized.append(item)
            else:
                normalized.append(Hypothesis(id=str(item), text=str(item)))
        if not normalized:
            raise ValueError("At least one hypothesis is required.")
        if len(normalized) > max_hypotheses:
            raise ValueError(f"At most {max_hypotheses} hypotheses are allowed.")
        if len({item.id for item in normalized}) != len(normalized):
            raise ValueError("Hypothesis IDs must be unique.")
        if not math.isfinite(interference_strength) or not 0 <= interference_strength <= 1:
            raise ValueError("interference_strength must be between 0 and 1.")

        self.hypotheses = tuple(normalized)
        self.interference_strength = float(interference_strength)
        self._indices = {item.id: index for index, item in enumerate(normalized)}
        self.amplitudes = np.full(len(normalized), 1 / math.sqrt(len(normalized)), dtype=np.complex128)

    def apply_interference(self, hypothesis_id: str, evidence_weight: float, phase: float) -> None:
        """Interfere evidence with one hypothesis, then renormalize.

        A phase near zero reinforces the candidate; a phase near pi suppresses it.
        Evidence weight is a finite magnitude in [0, 1].
        """
        if hypothesis_id not in self._indices:
            raise KeyError(f"Unknown hypothesis ID: {hypothesis_id}")
        if not math.isfinite(evidence_weight) or not 0 <= evidence_weight <= 1:
            raise ValueError("evidence_weight must be between 0 and 1.")
        if not math.isfinite(phase):
            raise ValueError("phase must be finite.")

        modifier = 1 + self.interference_strength * evidence_weight * np.exp(1j * phase)
        self.amplitudes[self._indices[hypothesis_id]] *= modifier
        self._renormalize()

    def _renormalize(self) -> None:
        norm = float(np.linalg.norm(self.amplitudes))
        if not math.isfinite(norm) or norm == 0:
            raise ValueError("Evidence eliminated every hypothesis; state cannot be normalized.")
        self.amplitudes /= norm

    def measure_probabilities(self) -> dict[str, float]:
        """Return Born-rule probabilities keyed by hypothesis ID."""
        probabilities = np.abs(self.amplitudes) ** 2
        return {
            hypothesis.id: float(probabilities[index])
            for index, hypothesis in enumerate(self.hypotheses)
        }

    def shannon_entropy(self) -> float:
        """Return Shannon entropy in bits for the current Born probabilities."""
        probabilities = np.fromiter(self.measure_probabilities().values(), dtype=float)
        positive = probabilities[probabilities > 0]
        return float(-np.sum(positive * np.log2(positive)))
