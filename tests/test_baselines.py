"""Unit tests for src/baselines.py (no official repo needed)."""

import numpy as np
import pandas as pd
import pytest

from src.baselines import (
    B1_FEATURES,
    coefficient_table,
    feature_matrix,
    fit_lr,
    majority_label,
    predict_lr,
    probs_frame,
    sym_probs,
    uniform_random,
)
from src.metrics import LABELS, PERM_IDX


def _toy():
    return pd.DataFrame({
        "text1": ["two young people", "a plane", "in hospital", "the red car", "dogs", "a big house"],
        "text2": ["two people", "a small plane", "inside a hospital", "a blue car", "cats", "a house"],
        "label": ["FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "EQUIVALENCE", "NEGATIVE_OTHER",
                  "NEGATIVE_OTHER", "FORWARD_ENTAILMENT"],
    })


def test_feature_matrix_order_and_swap():
    df = _toy().iloc[:1]
    X, Xs = feature_matrix(df), feature_matrix(df, swap=True)
    f = dict(zip(B1_FEATURES, X[0]))
    fs = dict(zip(B1_FEATURES, Xs[0]))
    assert f == {"jaccard": 2 / 3, "len_diff": 1.0, "t2_in_t1": 1.0, "t1_in_t2": 0.0, "shared": 2.0}
    assert fs["len_diff"] == -1.0 and fs["t1_in_t2"] == 1.0 and fs["t2_in_t1"] == 0.0
    assert fs["jaccard"] == f["jaccard"] and fs["shared"] == f["shared"]


def test_sym_probs_permutes_reverse_direction():
    p_fwd = np.array([[0.1, 0.6, 0.2, 0.1]])
    p_rev = np.array([[0.1, 0.2, 0.6, 0.1]])  # reverse says BWD -> sigma -> FWD
    np.testing.assert_allclose(sym_probs(p_fwd, p_rev), [[0.1, 0.6, 0.2, 0.1]])
    assert PERM_IDX == [0, 2, 1, 3]


def test_majority_tie_breaks_by_label_order():
    # FWD/BWD tie as on folds 1-4 (705 each): LABELS order (EQ, FWD, BWD, NEG) picks FWD
    train = pd.DataFrame({"label": ["BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT", "EQUIVALENCE",
                                    "BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT"]})
    lab, counts = majority_label(train)
    assert lab == "FORWARD_ENTAILMENT" and counts["NEGATIVE_OTHER"] == 0


def test_uniform_random_reproducible_and_streams_differ():
    a, b = uniform_random(500, 13, 1), uniform_random(500, 13, 1)
    assert (a == b).all() and set(a) == {0, 1, 2, 3}
    assert not (uniform_random(500, 13, 0) == a).all()
    assert not (uniform_random(500, 42, 1) == a).all()


def test_lr_probs_and_raw_coefficients_consistent():
    df = _toy()
    y = df["label"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    model = fit_lr(feature_matrix(df), y, C=1.0)
    p_std, p_sym = predict_lr(model, df)
    assert p_std.shape == p_sym.shape == (len(df), 4)
    np.testing.assert_allclose(p_std.sum(1), 1.0)
    # raw-unit coefficients reproduce the model's decision function on raw features
    raw = coefficient_table(model).query("units == 'raw'").set_index("label").loc[LABELS]
    X = feature_matrix(df)
    logits = X @ raw[B1_FEATURES].to_numpy().T + raw["intercept"].to_numpy()
    np.testing.assert_allclose(logits, model.decision_function(X), atol=1e-4)


def test_probs_frame_layout():
    p = np.full((2, 4), 0.25)
    df = probs_frame(["a", "b"], ["EQUIVALENCE"] * 2, p)
    assert list(df.columns) == ["instance_id", "pred_std"] + [f"p_std_{l}" for l in LABELS]
    df2 = probs_frame(["a", "b"], ["EQUIVALENCE"] * 2, p, ["EQUIVALENCE"] * 2, p)
    assert "pred_sym" in df2 and f"p_sym_{LABELS[0]}" in df2
