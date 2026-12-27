"""Command-line entry point for Superpose."""

from __future__ import annotations

import argparse
import math
import sys

from engine import CollapseController, Hypothesis, StateVector
from engine.bridge import IntegrationBridge, IntegrationError


def render_state(state: StateVector, label: str) -> None:
    probabilities = state.measure_probabilities()
    print(f"\n{label} | entropy {state.shannon_entropy():.3f} bits")
    for hypothesis in state.hypotheses:
        probability = probabilities[hypothesis.id]
        bars = "█" * round(probability * 30)
        print(f"  {hypothesis.text[:32]:32} {bars:<30} {probability:6.1%}")


def run_demo(query: str, threshold: float, strength: float, max_hypotheses: int) -> int:
    hypotheses = [
        Hypothesis("cache", "A stale cache is serving old data"),
        Hypothesis("origin", "The origin server is returning old data"),
        Hypothesis("network", "A network intermediary is altering the response"),
    ]
    state = StateVector(hypotheses, strength, max_hypotheses)
    controller = CollapseController(threshold)
    print(f"Query: {query}")
    render_state(state, "Initial superposition")
    evidence = [
        ("cache", 1.0, 0.0, "A cache-bypass request returns current data"),
        ("origin", 1.0, math.pi, "The origin server's response is current"),
        ("cache", 1.0, 0.0, "Clearing the cache resolves the stale response"),
    ]
    for hypothesis_id, weight, phase, description in evidence:
        state.apply_interference(hypothesis_id, weight, phase)
        render_state(state, f"Evidence: {description}")
        decision = controller.decide(state)
        if decision.status == "COLLAPSED":
            break
    print_decision(controller.decide(state), state)
    return 0


def print_decision(decision, state: StateVector) -> None:
    print(f"\n{decision.status}")
    if decision.winner:
        winner = next(item for item in state.hypotheses if item.id == decision.winner)
        print(f"Winner: {winner.text} ({decision.probabilities[decision.winner]:.1%})")
    else:
        contenders = [next(item for item in state.hypotheses if item.id == key).text for key in decision.top_hypotheses]
        print(f"Top hypotheses: {' | '.join(contenders)}")
        print(f"Decisive question: {decision.decisive_question}")


def load_config(path: str) -> dict:
    import yaml

    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quantum-inspired abductive reasoning")
    parser.add_argument("--query", help="Question or problem to reason about")
    parser.add_argument("--demo", action="store_true", help="Run the offline evidence-interference demonstration")
    parser.add_argument("--offline", action="store_true", help="Do not access configured integrations")
    parser.add_argument("--config", default="superpose_config.yaml", help="Path to YAML configuration")
    args = parser.parse_args(argv)

    query = args.query or input("What should Superpose reason about? ").strip()
    if not query:
        parser.error("A non-empty --query is required.")
    try:
        config = load_config(args.config)
        threshold = float(config.get("collapse_threshold", 0.75))
        strength = float(config.get("interference_strength", 0.8))
        max_hypotheses = int(config.get("max_hypotheses", 12))
        if args.demo:
            return run_demo(query, threshold, strength, max_hypotheses)

        bridge = IntegrationBridge(config, offline=args.offline)
        claims = bridge.read_claims(query)
        hypotheses_by_id: dict[str, Hypothesis] = {}
        for claim in claims:
            hypothesis_id = claim["hypothesis_id"]
            if not hypothesis_id:
                continue
            hypotheses_by_id.setdefault(
                hypothesis_id,
                Hypothesis(
                    hypothesis_id,
                    claim["claim"] or hypothesis_id,
                    claim.get("decisive_question"),
                ),
            )
        if not hypotheses_by_id:
            hypotheses_by_id = {
                "premise": Hypothesis("premise", f"The premise of “{query}” is accurate"),
                "incomplete": Hypothesis("incomplete", f"The query “{query}” lacks relevant context"),
                "alternative": Hypothesis("alternative", f"The premise of “{query}” is inaccurate"),
            }
        state = StateVector(hypotheses_by_id.values(), strength, max_hypotheses)
        render_state(state, "Initial superposition")
        for claim in claims:
            hypothesis_id = claim["hypothesis_id"]
            if hypothesis_id not in hypotheses_by_id:
                continue
            phase = 0.0 if claim["status"] == "verified" else math.pi
            state.apply_interference(hypothesis_id, min(1.0, max(0.0, claim["weight"])), phase)
            render_state(state, f"{claim['status'].title()} claim: {claim['claim']}")

        decision = CollapseController(threshold).decide(state)
        print_decision(decision, state)
        if decision.status == "SUPERPOSITION HELD":
            message = bridge.request_targeted_crawl(
                query,
                [item for item in decision.top_hypotheses],
                decision.entropy,
            )
            print(f"Fresh evidence: {message}")
        return 0
    except (IntegrationError, OSError, ValueError) as exc:
        print(f"Superpose error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
