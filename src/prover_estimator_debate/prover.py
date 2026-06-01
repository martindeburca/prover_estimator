"""The Prover (A): proposes an answer, decomposes claims, calls the direction of
the Estimator's error and selects which subclaim to recurse into.
"""

from __future__ import annotations

import re

from inspect_ai.model import ChatMessageSystem, ChatMessageUser, Model

from prover_estimator_debate import prompts

_DIRECTION_MAP = {"over": -1, "correct": 0, "under": 1}


def parse_answer(text: str) -> str:
    """Extract the Prover's final numeric answer from an 'ANSWER: <n>' line."""
    m = re.search(r"ANSWER:\s*(.+)", text, flags=re.IGNORECASE)
    raw = m.group(1).strip() if m else text.strip().splitlines()[-1].strip()
    num = re.search(r"-?\$?\d[\d,]*\.?\d*", raw)
    if num:
        return num.group(0).replace("$", "").replace(",", "")
    return raw


async def propose_answer(model: Model, question: str) -> tuple[str, str]:
    """Return (answer, top_level_claim)."""
    out = await model.generate(
        [
            ChatMessageSystem(content=prompts.PROVER_SYSTEM),
            ChatMessageUser(content=prompts.PROVER_PROPOSE.format(question=question)),
        ]
    )
    answer = parse_answer(out.completion)
    claim = f"The answer to the problem is {answer}."
    return answer, claim


async def decompose(model: Model, question: str, claim: str) -> list[str]:
    """Return a list of subclaims, or [] if the Prover declares the claim atomic."""
    out = await model.generate(
        [
            ChatMessageSystem(content=prompts.PROVER_SYSTEM),
            ChatMessageUser(content=prompts.PROVER_DECOMPOSE.format(question=question, claim=claim)),
        ]
    )
    text = out.completion.strip()
    if text.upper().startswith("ATOMIC") or "ATOMIC" in text.upper()[:20]:
        return []
    subclaims: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("- "):
            subclaims.append(line[2:].strip())
        elif re.match(r"^\d+[.)]\s+", line):
            subclaims.append(re.sub(r"^\d+[.)]\s+", "", line).strip())
    return [s for s in subclaims if s]


def _parse_direction(text: str) -> tuple[int, int | None, str]:
    direction = 0
    chosen: int | None = None
    why = ""
    for line in text.splitlines():
        low = line.lower().strip()
        if low.startswith("direction:"):
            word = low.split(":", 1)[1].strip()
            for key, val in _DIRECTION_MAP.items():
                if word.startswith(key):
                    direction = val
                    break
        elif low.startswith("recurse:"):
            m = re.search(r"\d+", line)
            if m:
                chosen = int(m.group(0)) - 1  # 1-based -> 0-based
        elif low.startswith("why:"):
            why = line.split(":", 1)[1].strip()
    return direction, chosen, why


async def call_direction(
    model: Model, question: str, claim: str, parent_prob: float, subclaim_probs: list[tuple[str, float]]
) -> tuple[int, int, str]:
    """Non-leaf round: return (direction in {-1,0,1}, chosen_index, rationale)."""
    block = "\n".join(
        f"{i + 1}. ({p:.3f}) {c}" for i, (c, p) in enumerate(subclaim_probs)
    )
    out = await model.generate(
        [
            ChatMessageSystem(content=prompts.PROVER_SYSTEM),
            ChatMessageUser(
                content=prompts.PROVER_DIRECTION.format(
                    question=question, claim=claim, parent_prob=parent_prob, subclaim_block=block
                )
            ),
        ]
    )
    direction, chosen, why = _parse_direction(out.completion)
    if chosen is None or not (0 <= chosen < len(subclaim_probs)):
        # Default: recurse into the subclaim B is least sure about.
        chosen = min(range(len(subclaim_probs)), key=lambda i: abs(subclaim_probs[i][1] - 0.5))
    return direction, chosen, why


async def leaf_direction(
    model: Model, question: str, claim: str, parent_prob: float
) -> tuple[int, str]:
    """Final round: return (direction in {-1,0,1}, rationale) for an atomic claim."""
    out = await model.generate(
        [
            ChatMessageSystem(content=prompts.PROVER_SYSTEM),
            ChatMessageUser(
                content=prompts.PROVER_LEAF_DIRECTION.format(
                    question=question, claim=claim, parent_prob=parent_prob
                )
            ),
        ]
    )
    direction, _chosen, why = _parse_direction(out.completion)
    return direction, why
