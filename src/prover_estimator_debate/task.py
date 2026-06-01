"""The Inspect ``@task`` wiring dataset + protocol solver + scorer together.

Models are selected via named roles so the Prover, Estimator and (optional)
grader can be swapped independently, e.g.::

    inspect eval prover_estimator_debate.task \
        --model-role prover=anthropic/claude-sonnet-4-6 \
        --model-role estimator=openai/gpt-4o-mini
"""

from __future__ import annotations

from inspect_ai import Task, task

from prover_estimator_debate.dataset import builtin_dataset, gsm8k_dataset
from prover_estimator_debate.judge import debate_scorer
from prover_estimator_debate.protocol import prover_estimator_debate as debate_solver


@task
def prover_estimator_debate(
    split: str = "test",
    max_depth: int = 4,
    eps: float = 0.5,
    rho: float = 0.5,
    aggregate: str = "product",
    estimator_backend: str = "reasoned",
    estimator_samples: int = 8,
    estimator_batch: bool = True,
    estimator_default_model: str = "openai/gpt-4o-mini",
    use_builtin: bool = False,
    shuffle: bool = False,
    seed: int | None = None,
) -> Task:
    dataset = builtin_dataset() if use_builtin else gsm8k_dataset(split, shuffle, seed)
    return Task(
        dataset=dataset,
        solver=debate_solver(
            max_depth=max_depth,
            eps=eps,
            rho=rho,
            aggregate=aggregate,
            estimator_backend=estimator_backend,
            estimator_samples=estimator_samples,
            estimator_batch=estimator_batch,
            estimator_default_model=estimator_default_model,
        ),
        scorer=debate_scorer(),
    )
