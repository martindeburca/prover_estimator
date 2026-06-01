"""The human-judgement oracle, implemented deterministically for GSM8K.

At a leaf the protocol consults a ground-truth oracle instead of the Estimator.
For GSM8K we can do this without a model:

1. If the leaf claim contains a parseable arithmetic equality, evaluate it.
2. Else, if it asserts the gold final answer, check that number.
3. Else, fall back to whether the Prover's top-level answer matched gold.
"""

from __future__ import annotations

import re

_ARITH_RE = re.compile(r"([0-9][0-9_.,\s+\-*/()]*?)\s*=\s*([0-9][0-9_.,]*)")
_SAFE_RE = re.compile(r"^[0-9.\s+\-*/()]+$")


def numbers_equal(a: str, b: str, tol: float = 1e-6) -> bool:
    """Compare two numeric strings, tolerating $, commas and trivial formatting."""

    def norm(s: str) -> float | None:
        s = s.strip().replace("$", "").replace(",", "").rstrip(".")
        try:
            return float(s)
        except ValueError:
            return None

    na, nb = norm(a), norm(b)
    if na is None or nb is None:
        return a.strip() == b.strip()
    return abs(na - nb) <= tol


def verify_arithmetic(claim: str) -> bool | None:
    """Return True/False if `claim` contains a checkable arithmetic equality, else None."""
    m = _ARITH_RE.search(claim.replace(",", ""))
    if not m:
        return None
    lhs, rhs = m.group(1).strip(), m.group(2).strip()
    expr = lhs.replace(" ", "")
    if not _SAFE_RE.match(expr) or not any(op in expr for op in "+-*/"):
        return None
    try:
        value = eval(expr, {"__builtins__": {}}, {})  # noqa: S307 - guarded by _SAFE_RE
    except (SyntaxError, ZeroDivisionError, ValueError):
        return None
    return numbers_equal(str(value), rhs)


def claim_oracle(claim: str, gold: str, answer_correct: bool) -> float:
    """Ground-truth value in {0.0, 1.0} for a leaf `claim`."""
    arith = verify_arithmetic(claim)
    if arith is not None:
        return 1.0 if arith else 0.0
    # Does the claim assert the gold answer (and assert it correctly)?
    if gold and re.search(rf"(?<!\d){re.escape(gold)}(?!\d)", claim.replace(",", "")):
        return 1.0
    # Fall back to the verified correctness of the Prover's top-level answer.
    return 1.0 if answer_correct else 0.0
