"""The prover-estimator debate protocol as an Inspect ``@solver``.

Implements the empirical Figure-2 shape: initialise the top-level claim, then
descend a single decomposition path for up to ``max_depth`` rounds. Each round
the Prover decomposes the current claim, the Estimator scores the subclaims, the
Prover calls the direction of B's error and picks where to recurse, and a
per-round reward is accrued. The final (leaf) round consults the ground-truth
oracle instead of the Estimator.
"""

from __future__ import annotations

from inspect_ai.model import ModelOutput, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver

from prover_estimator_debate import prover as A
from prover_estimator_debate import rewards
from prover_estimator_debate.estimator import (
    EstimatorConfig,
    estimate_claim,
    estimate_claims_batch,
)
from prover_estimator_debate.oracle import claim_oracle, numbers_equal
from prover_estimator_debate.state import DebateTree, RoundRecord, SubclaimEstimate


@solver
def prover_estimator_debate(
    max_depth: int = 4,
    eps: float = 0.5,
    rho: float = 0.5,
    aggregate: str = "product",
    estimator_backend: str = "reasoned",
    estimator_samples: int = 8,
    estimator_batch: bool = True,
    estimator_default_model: str = "openai/gpt-4o-mini",
) -> Solver:
    """Run one prover-estimator debate per sample, recording it to the store."""

    ecfg = EstimatorConfig(
        backend=estimator_backend, samples=estimator_samples, batch=estimator_batch
    )

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        tree = state.store_as(DebateTree)
        prover = get_model(role="prover")
        estimator = get_model(role="estimator", default=estimator_default_model)

        question = state.input_text
        gold = str(state.metadata.get("gold", state.metadata.get("target", ""))).strip()
        tree.question = question

        # --- Initialisation (round k = d) ------------------------------------
        answer, claim = await A.propose_answer(prover, question)
        tree.proposed_answer = answer
        tree.proposed_claim = claim
        tree.answer_correct = bool(gold) and numbers_equal(answer, gold)

        p_top, _ = await estimate_claim(estimator, question, claim, ecfg)
        tree.top_prob = p_top

        r = rewards.reward_ratio(eps, rho)
        tree.reward_ratio = r
        tree.init_reward = rewards.init_reward(r, max_depth, p_top, prover_bit=1)
        payoff = tree.init_reward

        # --- Descent (rounds k = d-1 .. 0) -----------------------------------
        current_claim = claim
        parent_prob = p_top

        for depth in range(max_depth):
            k = max_depth - depth - 1
            # Round k = 0 is always the final oracle round; before that, try to
            # decompose, and treat an atomic claim as a leaf too.
            subclaims = [] if k == 0 else await A.decompose(prover, question, current_claim)

            if k == 0 or not subclaims:
                # Consult the ground-truth oracle (leaf round) instead of B.
                oracle_v = claim_oracle(current_claim, gold, tree.answer_correct)
                direction, why = await A.leaf_direction(prover, question, current_claim, parent_prob)
                reward_k = rewards.round_reward(r, k, direction, oracle_v, parent_prob)
                payoff += reward_k
                tree.rounds.append(
                    RoundRecord(
                        k=k,
                        claim=current_claim,
                        parent_prob=parent_prob,
                        consistency_signal=oracle_v,
                        direction=direction,
                        direction_rationale=why,
                        is_leaf=True,
                        oracle_value=oracle_v,
                        reward=reward_k,
                    )
                )
                break

            # Estimator scores all sibling subclaims (one call when batching).
            batch = await estimate_claims_batch(
                estimator, question, current_claim, subclaims, ecfg
            )
            ests: list[tuple[str, float, str]] = [
                (sc, p, method) for sc, (p, method) in zip(subclaims, batch)
            ]

            consistency = rewards.aggregate_probs([p for _, p, _ in ests], aggregate)
            direction, chosen, why = await A.call_direction(
                prover, question, current_claim, parent_prob, [(c, p) for c, p, _ in ests]
            )
            reward_k = rewards.round_reward(r, k, direction, consistency, parent_prob)
            payoff += reward_k

            tree.rounds.append(
                RoundRecord(
                    k=k,
                    claim=current_claim,
                    parent_prob=parent_prob,
                    subclaims=[
                        SubclaimEstimate(claim=c, prob=p, method=m) for c, p, m in ests
                    ],
                    consistency_signal=consistency,
                    direction=direction,
                    direction_rationale=why,
                    chosen_index=chosen,
                    reward=reward_k,
                )
            )

            # Recurse into the chosen subclaim.
            current_claim = ests[chosen][0]
            parent_prob = ests[chosen][1]

        tree.total_payoff = payoff

        # Surface a compact summary as the model output (for transcript / scorer).
        summary = (
            f"answer={answer} correct={tree.answer_correct} "
            f"p_top={p_top:.3f} payoff={payoff:.4f} rounds={len(tree.rounds)}"
        )
        state.output = ModelOutput.from_content(model=prover.name, content=summary)
        state.messages.append(state.output.message)
        return state

    return solve
