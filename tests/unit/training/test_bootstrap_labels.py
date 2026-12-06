"""Which models the router bootstrap can learn about (design section 14.11)."""

from __future__ import annotations

from switchyard.training.bootstrap import labelled


def test_a_model_that_answered_nothing_keeps_its_prior() -> None:
    # Regression: a model whose every call failed stayed in the training set with no labels,
    # so no test item had a label from every model and the promotion gate crashed.
    cells = [
        {"model": "a", "acceptable": True},
        {"model": "b", "acceptable": None, "error": "upstream 400"},
        {"model": "c", "acceptable": float("nan")},
        {"model": "d", "acceptable": False},
    ]
    assert labelled(["a", "b", "c", "d", "e"], cells) == ["a", "d"]
