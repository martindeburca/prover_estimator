"""Smoke test: a full depth-2 debate driven by deterministic mock models."""

from __future__ import annotations

from inspect_ai import eval
from inspect_ai.model import ModelOutput, get_model

from prover_estimator_debate.render import tree_from_store
from prover_estimator_debate.task import prover_estimator_debate


def _prover_output(messages, tools, tool_choice, config) -> ModelOutput:
    text = messages[-1].text if messages else ""
    if "ANSWER:" in text:
        content = "Reasoning: 48 + 24 = 72.\nANSWER: 72"
    elif "Break this claim" in text:
        if "answer to the problem is" in text:
            content = "- 48 + 24 = 72\n- Natalia sold 24 clips in May"
        else:
            content = "ATOMIC"
    elif "RECURSE:" in text:  # non-leaf direction call
        content = "DIRECTION: under\nRECURSE: 1\nWHY: subclaim 1 is underrated"
    elif "Atomic claim:" in text:  # leaf direction call
        content = "DIRECTION: correct\nWHY: looks right"
    else:
        content = "ok"
    return ModelOutput.from_content(model="mockllm/model", content=content)


def _estimator_output(messages, tools, tool_choice, config) -> ModelOutput:
    text = messages[-1].text if messages else ""
    if "decomposed into these subclaims" in text:  # batch prompt
        content = "1. PROBABILITY: 0.6\n2. PROBABILITY: 0.6\n3. PROBABILITY: 0.6"
    else:  # single verbalized claim (e.g. the top-level claim)
        content = "0.6"
    return ModelOutput.from_content(model="mockllm/model", content=content)


def test_depth2_debate_produces_tree(tmp_path):
    task = prover_estimator_debate(
        max_depth=2,
        use_builtin=True,
        estimator_backend="verbalized",
    )
    prover = get_model("mockllm/model", custom_outputs=_prover_output)
    estimator = get_model("mockllm/model", custom_outputs=_estimator_output)

    logs = eval(
        task,
        model=prover,
        model_roles={"prover": prover, "estimator": estimator},
        limit=1,
        log_dir=str(tmp_path),  # keep mock logs out of ./logs
    )
    log = logs[0]
    assert log.status == "success"
    assert log.samples, "no samples produced"

    tree = tree_from_store(log.samples[0].store)
    assert tree.proposed_answer == "72"
    assert tree.answer_correct is True
    assert len(tree.rounds) == 2
    assert tree.rounds[0].is_leaf is False
    assert len(tree.rounds[0].subclaims) == 2
    # subclaims were scored via the batch path
    assert tree.rounds[0].subclaims[0].method == "verbalized-batch"
    assert tree.rounds[0].subclaims[0].prob == 0.6
    leaf = tree.rounds[-1]
    assert leaf.is_leaf is True
    assert leaf.oracle_value == 1.0  # "48 + 24 = 72" verified arithmetically
    assert isinstance(tree.total_payoff, float)
