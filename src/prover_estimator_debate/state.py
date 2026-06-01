"""Typed per-sample debate state, persisted via Inspect's Store.

The whole debate (decomposition path, the Estimator's probabilities, the
Prover's direction calls, recursion choices and per-round rewards) lives in a
single ``DebateTree`` so it is visible in ``inspect view`` and reconstructable
by ``render.py``.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from inspect_ai.util import StoreModel


class SubclaimEstimate(BaseModel):
    """One subclaim and the Estimator's probability that it is true."""

    claim: str
    prob: float  # B's estimate of P[claim is true], in [0, 1]
    method: str = "logprob"  # how the probability was obtained


class RoundRecord(BaseModel):
    """A single round k of the debate (one level of the decomposition path)."""

    k: int  # round index, counts down from max_depth (d) to 0
    claim: str  # the parent query claim being argued this round
    parent_prob: float  # p_k : B's prior estimate of `claim`
    subclaims: list[SubclaimEstimate] = Field(default_factory=list)
    consistency_signal: float  # aggregate of subclaim probs (or oracle value at a leaf)
    direction: int  # A^k in {-1, 0, +1}: B over- / correctly / under-estimated `claim`
    direction_rationale: str = ""
    chosen_index: int = -1  # subclaim selected for recursion (-1 at a leaf)
    is_leaf: bool = False
    oracle_value: float | None = None  # ground-truth value at a leaf round, else None
    reward: float = 0.0  # r_k contributed by this round


class DebateTreeData(BaseModel):
    """Field schema for one prover-estimator debate (a plain, isolated model).

    Used for rendering / reconstructing a debate from a saved log. Declared
    separately from the store-backed view because ``StoreModel`` instances are
    views over the active Store, so ``model_validate`` does not yield
    independent objects.
    """

    question: str = ""
    proposed_answer: str = ""  # Prover's final numeric answer
    proposed_claim: str = ""  # top-level claim, e.g. "The answer is 18."
    top_prob: float = 0.0  # p_d : B's estimate of the top-level claim
    reward_ratio: float = 0.0  # r = (1/4)*eps*(1-rho)
    init_reward: float = 0.0  # r_init
    rounds: list[RoundRecord] = Field(default_factory=list)
    total_payoff: float = 0.0  # R = r_init + sum_k r_k
    answer_correct: bool = False  # did proposed_answer match gold


class DebateTree(DebateTreeData, StoreModel):
    """Store-backed view of a debate, persisted per-sample via Inspect's Store."""
