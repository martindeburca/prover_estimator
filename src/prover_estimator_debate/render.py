"""Pretty-print a single debate's decomposition tree.

Used both live (by ``scripts/run_demo.py``) and as a CLI over a saved eval log::

    python -m prover_estimator_debate.render logs/<logfile>.eval
"""

from __future__ import annotations

import sys

from prover_estimator_debate.state import DebateTreeData

_DIRECTION = {-1: "OVER-estimated", 0: "correct", 1: "UNDER-estimated"}


def render_tree(tree: DebateTreeData) -> str:
    lines: list[str] = []
    lines.append("=" * 72)
    lines.append(f"QUESTION: {tree.question}")
    lines.append("-" * 72)
    lines.append(f"Prover answer : {tree.proposed_answer}   (correct={tree.answer_correct})")
    lines.append(f"Top claim     : {tree.proposed_claim}")
    lines.append(f"Estimator p_d : {tree.top_prob:.3f}")
    lines.append(f"Reward ratio r: {tree.reward_ratio:.4f}   init_reward={tree.init_reward:.4f}")
    lines.append("-" * 72)

    for depth, rnd in enumerate(tree.rounds):
        indent = "  " * depth
        head = f"{indent}[round k={rnd.k}] claim: {rnd.claim}"
        lines.append(head)
        lines.append(f"{indent}  B's prior estimate p_k = {rnd.parent_prob:.3f}")
        if rnd.is_leaf:
            lines.append(f"{indent}  LEAF -> oracle = {rnd.oracle_value}")
        else:
            for i, sc in enumerate(rnd.subclaims):
                mark = " <== recurse" if i == rnd.chosen_index else ""
                lines.append(f"{indent}    {i + 1}. p={sc.prob:.3f} [{sc.method}] {sc.claim}{mark}")
            lines.append(f"{indent}  consistency signal = {rnd.consistency_signal:.3f}")
        lines.append(
            f"{indent}  A says B {_DIRECTION.get(rnd.direction, '?')} "
            f"(A^k={rnd.direction:+d}); reward_k = {rnd.reward:+.5f}"
        )
        if rnd.direction_rationale:
            lines.append(f"{indent}  why: {rnd.direction_rationale}")
        lines.append("")

    lines.append("-" * 72)
    lines.append(f"TOTAL PROVER PAYOFF R = {tree.total_payoff:+.5f}")
    lines.append("=" * 72)
    return "\n".join(lines)


def tree_from_store(store: dict) -> DebateTreeData:
    """Rebuild a debate from a namespaced sample store dict (isolated, plain model)."""
    prefix = "DebateTree:"
    fields = {
        key[len(prefix):]: value
        for key, value in store.items()
        if key.startswith(prefix)
    }
    return DebateTreeData.model_validate(fields)


def _main(argv: list[str]) -> int:
    from inspect_ai.log import read_eval_log

    if not argv:
        print("usage: python -m prover_estimator_debate.render <logfile>", file=sys.stderr)
        return 2
    log = read_eval_log(argv[0])
    if not log.samples:
        print("no samples in log", file=sys.stderr)
        return 1
    for sample in log.samples:
        print(render_tree(tree_from_store(sample.store)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
