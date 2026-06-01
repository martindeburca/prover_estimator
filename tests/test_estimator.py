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
    probability_from_logprobs,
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


async def test_estimate_claim_clamps_range():
    # mockllm returns a fixed string with no logprobs -> falls back to sampling.
    model = get_model("mockllm/model")
    cfg = EstimatorConfig(backend="logprob", samples=4)
    p, method = await estimate_claim(model, "Q", "some claim", cfg)
    assert 0.0 <= p <= 1.0
    assert method in ("logprob", "sample")
