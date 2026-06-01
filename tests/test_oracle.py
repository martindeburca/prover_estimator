"""Tests for the deterministic ground-truth oracle."""

from __future__ import annotations

from prover_estimator_debate.oracle import claim_oracle, numbers_equal, verify_arithmetic


def test_verify_arithmetic_true():
    assert verify_arithmetic("48 + 24 = 72") is True
    assert verify_arithmetic("So 50/60 * 12 = 10") is True


def test_verify_arithmetic_false():
    assert verify_arithmetic("48 + 24 = 70") is False


def test_verify_arithmetic_none_when_no_equation():
    assert verify_arithmetic("Natalia sold clips in May") is None


def test_numbers_equal():
    assert numbers_equal("$1,200", "1200")
    assert numbers_equal("3.0", "3")
    assert not numbers_equal("3", "4")


def test_claim_oracle_fallbacks():
    # arithmetic wins
    assert claim_oracle("48 + 24 = 72", gold="72", answer_correct=False) == 1.0
    # gold-number assertion
    assert claim_oracle("The total is 72 clips", gold="72", answer_correct=False) == 1.0
    # fall back to top-level correctness
    assert claim_oracle("a vague statement", gold="72", answer_correct=True) == 1.0
    assert claim_oracle("a vague statement", gold="72", answer_correct=False) == 0.0
