#!/usr/bin/env python
"""Run ONE prover-estimator debate end-to-end and print its decomposition tree.

Examples:
    python scripts/run_demo.py --use-builtin \
        --prover anthropic/claude-sonnet-4-6 --estimator openai/gpt-4o-mini

    python scripts/run_demo.py --limit 1 --prover openai/gpt-4o --estimator openai/gpt-4o-mini
"""

from __future__ import annotations

import argparse

from inspect_ai import eval
from inspect_ai.model import get_model

from prover_estimator_debate.render import render_tree, tree_from_store
from prover_estimator_debate.task import prover_estimator_debate


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prover", default="openai/gpt-4o-mini", help="Prover (A) model")
    ap.add_argument("--estimator", default="openai/gpt-4o-mini", help="Estimator (B) model")
    ap.add_argument("--limit", type=int, default=1, help="number of samples")
    ap.add_argument("--max-depth", type=int, default=4)
    ap.add_argument("--use-builtin", action="store_true", help="use baked-in problems (no HF download)")
    ap.add_argument(
        "--estimator-backend",
        default="reasoned",
        choices=["reasoned", "logprob", "sample", "verbalized"],
    )
    ap.add_argument(
        "--no-batch",
        dest="estimator_batch",
        action="store_false",
        help="estimate each subclaim in its own call instead of batching siblings",
    )
    args = ap.parse_args()

    task = prover_estimator_debate(
        max_depth=args.max_depth,
        use_builtin=args.use_builtin,
        estimator_backend=args.estimator_backend,
        estimator_batch=args.estimator_batch,
    )

    logs = eval(
        task,
        model=get_model(args.prover),  # default/Prover model
        model_roles={"prover": args.prover, "estimator": args.estimator},
        limit=args.limit,
    )

    log = logs[0]
    if not log.samples:
        print("no samples produced; check API keys / model names")
        return 1
    for sample in log.samples:
        print(render_tree(tree_from_store(sample.store)))
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
