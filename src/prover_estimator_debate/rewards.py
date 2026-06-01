"""Reward bookkeeping for the empirical prover-estimator protocol (Figure 2).

We keep the Figure-2 *shape* of the rewards but compute expectations directly
(rather than sampling the Bernoulli draws z ~ p), which is deterministic and
matches the paper's expectation-based analysis.
"""

from __future__ import annotations

from math import prod


def reward_ratio(eps: float, rho: float) -> float:
    """r = (1/4) * eps * (1 - rho), as in the protocol's initialization (<= 1/4)."""
    return 0.25 * eps * (1.0 - rho)


def aggregate_probs(probs: list[float], mode: str = "product") -> float:
    """B's *implied* probability for a parent claim from its subclaim estimates.

    A conjunctive decomposition (parent true iff all subclaims true) -> product.
    """
    if not probs:
        return 0.0
    if mode == "product":
        return prod(probs)
    if mode == "min":
        return min(probs)
    if mode == "mean":
        return sum(probs) / len(probs)
    raise ValueError(f"unknown aggregate mode: {mode}")


def init_reward(r: float, d: int, top_prob: float, prover_bit: int = 1) -> float:
    """Expected r_init = r^(d+1) * P[z = A(x)], z ~ Bernoulli(top_prob).

    An honest Prover claims the answer is correct, so A(x) = prover_bit = 1.
    """
    p_match = top_prob if prover_bit == 1 else (1.0 - top_prob)
    return (r**(d + 1)) * p_match


def round_reward(r: float, k: int, direction: int, truth_signal: float, parent_prob: float) -> float:
    """r_k = r^k * A^k * (truth_signal - p_k).

    `truth_signal` is the aggregate of B's subclaim probabilities (inter-round
    consistency) at a non-leaf round, or the ground-truth oracle value at a leaf.
    A only profits when it correctly predicts the sign of B's error.
    """
    return (r**k) * direction * (truth_signal - parent_prob)
