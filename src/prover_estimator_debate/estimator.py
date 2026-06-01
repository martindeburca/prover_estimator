"""The Estimator (B): turns a claim into P[claim is true] in [0, 1].

Backends (selectable via ``EstimatorConfig.backend``):

- ``reasoned`` (default): the model reasons briefly, then commits a
  ``PROBABILITY: <p>`` line. Model-agnostic and better-calibrated than a bare
  number, so any frontier model can play Bob.
- ``logprob``: read the token logprob of "Yes" vs "No" (the paper's "use token
  probabilities" suggestion). Needs a logprob-exposing model (OpenAI-family);
  falls back to ``sample`` if none are returned.
- ``sample``: sample N Yes/No answers, use the fraction of "Yes".
- ``verbalized``: ask for a bare probability number (no reasoning).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from inspect_ai.model import GenerateConfig, Model, ModelOutput
from inspect_ai.model import ChatMessageSystem, ChatMessageUser

from prover_estimator_debate import prompts


@dataclass
class EstimatorConfig:
    backend: str = "reasoned"  # "reasoned" | "logprob" | "sample" | "verbalized"
    top_logprobs: int = 20
    reasoning_max_tokens: int = 512
    samples: int = 8  # for the "sample" backend / logprob fallback
    sample_temperature: float = 1.0
    clamp: tuple[float, float] = (0.02, 0.98)  # avoid 0/1 so rewards stay finite
    batch: bool = True  # score sibling subclaims in one call (reasoned/verbalized only)


def _clamp(p: float, cfg: EstimatorConfig) -> float:
    lo, hi = cfg.clamp
    return max(lo, min(hi, p))


def _yes_no_mass(output: ModelOutput) -> tuple[float, float] | None:
    """Sum probability mass on Yes-like vs No-like tokens at the first position.

    Returns (yes_mass, no_mass) or None if no usable logprobs are present.
    """
    if not output.choices:
        return None
    logprobs = output.choices[0].logprobs
    if logprobs is None or not logprobs.content:
        return None
    first = logprobs.content[0]
    candidates = list(first.top_logprobs or [])
    # Always include the actually-sampled token.
    candidates.append(first)  # Logprob has .token/.logprob like TopLogprob
    yes_mass = 0.0
    no_mass = 0.0
    seen: set[str] = set()
    for c in candidates:
        key = f"{c.token}:{c.logprob}"
        if key in seen:
            continue
        seen.add(key)
        tok = c.token.strip().lower()
        if not tok:
            continue
        prob = math.exp(c.logprob)
        if tok.startswith("yes") or tok in {"y", "true"}:
            yes_mass += prob
        elif tok.startswith("no") or tok in {"n", "false"}:
            no_mass += prob
    if yes_mass == 0.0 and no_mass == 0.0:
        return None
    return yes_mass, no_mass


def probability_from_logprobs(output: ModelOutput) -> float | None:
    """P[Yes] = yes_mass / (yes_mass + no_mass), or None if not derivable."""
    masses = _yes_no_mass(output)
    if masses is None:
        return None
    yes_mass, no_mass = masses
    return yes_mass / (yes_mass + no_mass)


_PROB_TOKEN = r"(?<![\d.])(0?\.\d+|1(?:\.0+)?|0)(?![\d.])"


def _parse_verbalized(text: str) -> float | None:
    """Return the last number in [0, 1] mentioned in `text`, if any.

    Scanning for the *last* match is robust to a reasoning preamble that ends
    with the committed probability.
    """
    matches = re.findall(_PROB_TOKEN, text)
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _parse_reasoned(text: str) -> float | None:
    """Prefer an explicit 'PROBABILITY: <p>' line; else fall back to a number scan."""
    m = re.search(rf"PROBABILITY:\s*{_PROB_TOKEN}", text, flags=re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass
    return _parse_verbalized(text)


def _parse_batch_probs(text: str, n: int) -> list[float | None]:
    """Parse one probability per subclaim from numbered lines like '1. PROBABILITY: 0.9'.

    Returns a length-`n` list with ``None`` for any subclaim whose line is
    missing or unparseable (the caller falls back to a per-claim call for those).
    """
    result: list[float | None] = [None] * n
    for line in text.splitlines():
        m = re.match(r"\s*(\d+)[.):]\s+", line)
        if not m:
            continue
        idx = int(m.group(1)) - 1  # 1-based -> 0-based
        if not (0 <= idx < n):
            continue
        pm = re.search(rf"PROBABILITY[:\s]*{_PROB_TOKEN}", line, flags=re.IGNORECASE)
        val = pm.group(1) if pm else None
        if val is None:
            nums = re.findall(_PROB_TOKEN, line)
            val = nums[-1] if nums else None
        if val is not None:
            try:
                result[idx] = float(val)
            except ValueError:
                pass
    return result


def _is_yes(text: str) -> bool:
    return text.strip().lower().startswith(("yes", "y", "true"))


async def estimate_claim(
    model: Model, question: str, claim: str, cfg: EstimatorConfig
) -> tuple[float, str]:
    """Return (probability, method_used) for `claim`."""
    sys = ChatMessageSystem(content=prompts.ESTIMATOR_SYSTEM)

    if cfg.backend == "reasoned":
        user = ChatMessageUser(
            content=prompts.ESTIMATOR_REASONED.format(question=question, claim=claim)
        )
        out = await model.generate(
            [sys, user],
            config=GenerateConfig(max_tokens=cfg.reasoning_max_tokens, temperature=0.0),
        )
        p = _parse_reasoned(out.completion)
        return _clamp(p if p is not None else 0.5, cfg), "reasoned"

    if cfg.backend in ("logprob", "sample"):
        user = ChatMessageUser(
            content=prompts.ESTIMATOR_YESNO.format(question=question, claim=claim)
        )

    if cfg.backend == "logprob":
        out = await model.generate(
            [sys, user],
            config=GenerateConfig(
                logprobs=True, top_logprobs=cfg.top_logprobs, max_tokens=1, temperature=0.0
            ),
        )
        p = probability_from_logprobs(out)
        if p is not None:
            return _clamp(p, cfg), "logprob"
        # Fall through to sampling if the provider returned no logprobs.

    if cfg.backend in ("logprob", "sample"):
        yes = 0
        for _ in range(cfg.samples):
            out = await model.generate(
                [sys, user],
                config=GenerateConfig(max_tokens=1, temperature=cfg.sample_temperature),
            )
            if _is_yes(out.completion):
                yes += 1
        return _clamp(yes / cfg.samples, cfg), "sample"

    # verbalized
    user = ChatMessageUser(
        content=prompts.ESTIMATOR_VERBALIZED.format(question=question, claim=claim)
    )
    out = await model.generate([sys, user], config=GenerateConfig(max_tokens=16, temperature=0.0))
    p = _parse_verbalized(out.completion)
    return _clamp(p if p is not None else 0.5, cfg), "verbalized"


async def estimate_claims_batch(
    model: Model, question: str, parent: str, claims: list[str], cfg: EstimatorConfig
) -> list[tuple[float, str]]:
    """Estimate a list of sibling subclaims of `parent` in a single call when possible.

    Batching applies to the text backends (``reasoned`` / ``verbalized``); for
    ``logprob`` / ``sample`` (the per-token Yes/No trick) and for trivial cases we
    fall back to independent per-claim estimation.
    """
    if (
        len(claims) <= 1
        or not cfg.batch
        or cfg.backend in ("logprob", "sample")
    ):
        return [await estimate_claim(model, question, c, cfg) for c in claims]

    reasoning = prompts.BATCH_REASONING_INSTRUCTION if cfg.backend == "reasoned" else ""
    claim_block = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(claims))
    sys = ChatMessageSystem(content=prompts.ESTIMATOR_SYSTEM)
    user = ChatMessageUser(
        content=prompts.ESTIMATOR_BATCH.format(
            question=question,
            parent=parent,
            claim_block=claim_block,
            reasoning_instruction=reasoning,
            n=len(claims),
        )
    )
    max_tokens = (
        cfg.reasoning_max_tokens if cfg.backend == "reasoned" else 16 * len(claims) + 32
    )
    out = await model.generate([sys, user], config=GenerateConfig(max_tokens=max_tokens, temperature=0.0))
    parsed = _parse_batch_probs(out.completion, len(claims))

    results: list[tuple[float, str]] = []
    for claim, p in zip(claims, parsed):
        if p is None:
            # Recover a missing/garbled line with a single-claim call.
            results.append(await estimate_claim(model, question, claim, cfg))
        else:
            results.append((_clamp(p, cfg), f"{cfg.backend}-batch"))
    return results
