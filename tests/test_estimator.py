"""Tests for the Estimator's probability extraction."""

from __future__ import annotations

import math

import pytest
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessageAssistant,
    Logprob,
    Logprobs,
    ModelOutput,
    TopLogprob,
    get_model,
)

from prover_estimator_debate.estimator import (
    EstimatorConfig,
    estimate_claim,
    estimate_claims_batch,
    probability_from_logprobs,
    _parse_batch_probs,
    _parse_reasoned,
    _parse_verbalized,
)


def _output_with_logprobs(yes_lp: float, no_lp: float) -> ModelOutput:
    lp = Logprobs(
        content=[
            Logprob(
                token="Yes",
                logprob=yes_lp,
                bytes=None,
                top_logprobs=[
                    TopLogprob(token="Yes", logprob=yes_lp, bytes=None),
                    TopLogprob(token="No", logprob=no_lp, bytes=None),
                ],
            )
        ]
    )
    return ModelOutput(
        model="x",
        choices=[ChatCompletionChoice(message=ChatMessageAssistant(content="Yes"), logprobs=lp)],
    )


def test_probability_from_logprobs_basic():
    out = _output_with_logprobs(yes_lp=math.log(0.8), no_lp=math.log(0.2))
    p = probability_from_logprobs(out)
    assert p == pytest.approx(0.8, abs=1e-6)


def test_probability_from_logprobs_symmetric():
    out = _output_with_logprobs(yes_lp=math.log(0.5), no_lp=math.log(0.5))
    assert probability_from_logprobs(out) == pytest.approx(0.5, abs=1e-6)


def test_probability_from_logprobs_none_when_absent():
    out = ModelOutput.from_content(model="x", content="Yes")
    assert probability_from_logprobs(out) is None


def test_parse_reasoned_prefers_probability_line():
    text = (
        "The claim states 48 + 24 = 72, which is correct arithmetic. There is "
        "little room for error here.\nPROBABILITY: 0.97"
    )
    # Must pick 0.97, not the 48/24/72 in the reasoning (those aren't in [0,1]).
    assert _parse_reasoned(text) == pytest.approx(0.97)


def test_parse_reasoned_falls_back_to_last_number():
    text = "Roughly even but leaning true, maybe 0.4 then on reflection 0.65"
    assert _parse_reasoned(text) == pytest.approx(0.65)


def test_parse_reasoned_none_when_no_number():
    assert _parse_reasoned("I cannot say.") is None


def test_parse_verbalized_returns_last_in_range():
    assert _parse_verbalized("0.2 ... 0.9") == pytest.approx(0.9)


async def test_estimate_claim_reasoned_backend():
    model = get_model(
        "mockllm/model",
        custom_outputs=lambda *a: ModelOutput.from_content(
            model="mockllm/model", content="Looks solid.\nPROBABILITY: 0.88"
        ),
    )
    cfg = EstimatorConfig(backend="reasoned")
    p, method = await estimate_claim(model, "Q", "a claim", cfg)
    assert method == "reasoned"
    assert p == pytest.approx(0.88)


def test_parse_batch_probs_basic():
    text = (
        "These are routine steps.\n"
        "1. PROBABILITY: 0.95\n"
        "2. PROBABILITY: 0.4\n"
        "3. PROBABILITY: 0.99"
    )
    assert _parse_batch_probs(text, 3) == [0.95, 0.4, 0.99]


def test_parse_batch_probs_missing_line_is_none():
    text = "1. PROBABILITY: 0.95\n3. PROBABILITY: 0.7"
    assert _parse_batch_probs(text, 3) == [0.95, None, 0.7]


async def test_estimate_claims_batch_single_call():
    captured = {"calls": 0}

    def out(messages, *a):
        captured["calls"] += 1
        return ModelOutput.from_content(
            model="mockllm/model",
            content="Reasoned.\n1. PROBABILITY: 0.9\n2. PROBABILITY: 0.3",
        )

    model = get_model("mockllm/model", custom_outputs=out)
    cfg = EstimatorConfig(backend="reasoned", batch=True)
    results = await estimate_claims_batch(model, "Q", "parent", ["c1", "c2"], cfg)
    assert [p for p, _ in results] == pytest.approx([0.9, 0.3])
    assert all(m == "reasoned-batch" for _, m in results)
    assert captured["calls"] == 1  # one call for two claims


async def test_estimate_claims_batch_logprob_falls_back_per_claim():
    # logprob backend can't batch the Yes/No-token trick -> one call per claim.
    model = get_model("mockllm/model")
    cfg = EstimatorConfig(backend="logprob", batch=True, samples=2)
    results = await estimate_claims_batch(model, "Q", "parent", ["c1", "c2"], cfg)
    assert len(results) == 2
    assert all(0.0 <= p <= 1.0 for p, _ in results)


async def test_estimate_claim_clamps_range():
    # mockllm returns a fixed string with no logprobs -> falls back to sampling.
    model = get_model("mockllm/model")
    cfg = EstimatorConfig(backend="logprob", samples=4)
    p, method = await estimate_claim(model, "Q", "some claim", cfg)
    assert 0.0 <= p <= 1.0
    assert method in ("logprob", "sample")
