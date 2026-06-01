"""Prover-Estimator Debate protocol (arXiv:2506.13609) on Inspect.

An empirical adaptation (the paper's Section D recommendations) of the
prover-estimator debate protocol: an asymmetric debate where a Prover (A)
decomposes a problem into subclaims and chooses where to recurse, while an
Estimator (B) only assigns probabilities to subclaims. A collects per-round
reward by correctly predicting the direction of B's estimation error; the final
round defers to a ground-truth oracle.
"""

from prover_estimator_debate.task import prover_estimator_debate

__all__ = ["prover_estimator_debate"]
