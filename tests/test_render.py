"""Tests for reconstructing/rendering a debate from a store dict."""

from __future__ import annotations

from prover_estimator_debate.render import render_tree, tree_from_store
from prover_estimator_debate.state import DebateTree, DebateTreeData


def test_tree_from_store_is_isolated():
    # Regression: DebateTree is a StoreModel (a view over the active Store), so
    # reconstructing via it returned a shared object. tree_from_store must yield
    # independent trees for independent stores.
    a = tree_from_store({"DebateTree:question": "AAA", "DebateTree:total_payoff": 1.0})
    b = tree_from_store({"DebateTree:question": "BBB", "DebateTree:total_payoff": 2.0})
    assert a.question == "AAA"
    assert b.question == "BBB"
    assert a.total_payoff == 1.0
    assert b.total_payoff == 2.0


def test_store_view_and_plain_model_share_fields():
    # The store-backed view must expose exactly the plain model's data fields
    # (plus StoreModel's own store/instance), so reconstruction can't drift.
    data_fields = set(DebateTreeData.model_fields)
    view_fields = set(DebateTree.model_fields) - {"store", "instance"}
    assert view_fields == data_fields


def test_render_tree_runs():
    tree = tree_from_store(
        {
            "DebateTree:question": "Q",
            "DebateTree:proposed_answer": "42",
            "DebateTree:rounds": [
                {
                    "k": 0,
                    "claim": "c",
                    "parent_prob": 0.9,
                    "consistency_signal": 1.0,
                    "direction": 0,
                    "is_leaf": True,
                    "oracle_value": 1.0,
                    "reward": 0.0,
                }
            ],
        }
    )
    out = render_tree(tree)
    assert "QUESTION: Q" in out
    assert "LEAF -> oracle = 1.0" in out
