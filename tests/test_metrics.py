"""Tests that src/metrics.py matches the official DiCo-NLI scorer.

The official-scorer comparison needs the git-ignored official repo
(`SemEval-2027-Task-2-DiCo-NLI/`) and is skipped if it is missing.
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.metrics import (
    ID2LABEL,
    LABEL2ID,
    LABELS,
    PERM_IDX,
    dico_metrics,
    is_soft_consistent,
    reversible_pairs,
    sigma,
)

ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_REPO = ROOT / "SemEval-2027-Task-2-DiCo-NLI"
DEV_REF = OFFICIAL_REPO / "final_data/dev/dico_nli_dev_track1_reference.csv"
PROB_FILES = ["baseline_deberta_base_f0_probs.csv", "cons_js05_deberta_base_f0_probs.csv"]
PRED_COLS = ["pred_std", "pred_sym"]

# README "1차 공식 Dev 벤치마크 요약": (weighted F1, SoftCons, HardCons), 4 decimals.
README_ROWS = {
    ("baseline_deberta_base_f0_probs.csv", "pred_std"): (0.8103, 0.8520, 0.7978),
    ("baseline_deberta_base_f0_probs.csv", "pred_sym"): (0.8072, 0.9097, 0.8267),
    ("cons_js05_deberta_base_f0_probs.csv", "pred_std"): (0.8173, 0.8773, 0.8087),
    ("cons_js05_deberta_base_f0_probs.csv", "pred_sym"): (0.8197, 0.9097, 0.8267),
}

needs_official = pytest.mark.skipif(
    not DEV_REF.exists(), reason="official repo / dev reference.csv not present"
)


# ---------------------------------------------------------------- sigma
def test_sigma_is_involution():
    for label in LABELS:
        assert sigma(sigma(label)) == label
    for i in range(len(LABELS)):
        assert PERM_IDX[PERM_IDX[i]] == i


def test_sigma_values():
    assert sigma("EQUIVALENCE") == "EQUIVALENCE"
    assert sigma("FORWARD_ENTAILMENT") == "BACKWARD_ENTAILMENT"
    assert sigma("BACKWARD_ENTAILMENT") == "FORWARD_ENTAILMENT"
    assert sigma("NEGATIVE_OTHER") == "NEGATIVE_OTHER"
    assert sorted(PERM_IDX) == list(range(len(LABELS)))
    assert all(ID2LABEL[LABEL2ID[l]] == l for l in LABELS)


# ---------------------------------------------------------------- SoftCons rule
@pytest.mark.parametrize(
    "fwd,bwd,expected",
    [
        ("EQUIVALENCE", "EQUIVALENCE", True),
        ("FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", True),
        ("BACKWARD_ENTAILMENT", "FORWARD_ENTAILMENT", True),
        ("NEGATIVE_OTHER", "NEGATIVE_OTHER", False),  # the official rule: NEG is never consistent
        ("NEGATIVE_OTHER", "EQUIVALENCE", False),
        ("EQUIVALENCE", "NEGATIVE_OTHER", False),
        ("FORWARD_ENTAILMENT", "FORWARD_ENTAILMENT", False),
        ("EQUIVALENCE", "FORWARD_ENTAILMENT", False),
    ],
)
def test_soft_consistency_rule(fwd, bwd, expected):
    assert is_soft_consistent(fwd, bwd) is expected
    assert is_soft_consistent(bwd, fwd) is expected  # symmetric, so pair order is irrelevant


def _toy_ref():
    """Two reversible pairs (a, b) and one unpaired NEG item c."""
    return pd.DataFrame(
        {
            "instance_id": ["a1", "a2", "b1", "b2", "c"],
            "reverse_pair_id": ["a2", "a1", "b2", "b1", None],
            "label": [
                "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT",
                "EQUIVALENCE", "EQUIVALENCE",
                "NEGATIVE_OTHER",
            ],
        }
    )


def test_toy_metrics():
    ref = _toy_ref()
    assert reversible_pairs(ref) == [("a1", "a2"), ("b1", "b2")]
    # pair a: correct and consistent; pair b: NEG-NEG (inconsistent, wrong); c ignored by pair metrics
    pred = {"a1": "FORWARD_ENTAILMENT", "a2": "BACKWARD_ENTAILMENT",
            "b1": "NEGATIVE_OTHER", "b2": "NEGATIVE_OTHER", "c": "EQUIVALENCE"}
    m = dico_metrics(ref, pred)
    assert m["n_pairs"] == 2
    assert m["soft_cons"] == 0.5 and m["soft_pairs"] == 1
    assert m["hard_cons"] == 0.5 and m["hard_pairs"] == 1
    assert m["composite"] == pytest.approx(0.5 * (m["weighted_f1"] + m["hard_cons"]))


def test_missing_reverse_id_raises():
    ref = _toy_ref().iloc[:3]  # a1, a2, b1 -> b1's reverse b2 is missing
    with pytest.raises(ValueError):
        reversible_pairs(ref)


def test_old_wrapper_delegates():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.train_baseline import compute_local_dico_metrics

    ref = _toy_ref()
    pred = {"a1": "FORWARD_ENTAILMENT", "a2": "BACKWARD_ENTAILMENT",
            "b1": "NEGATIVE_OTHER", "b2": "NEGATIVE_OTHER", "c": "NEGATIVE_OTHER"}
    assert compute_local_dico_metrics(ref, pred) == dico_metrics(ref, pred)


# ---------------------------------------------------------------- vs. official scorer
def _official_scores(pred_df: pd.DataFrame, tmp_path: Path) -> dict:
    """Run the official scorer CLI on `pred_df` (instance_id, label) and return scores.json."""
    pred_path = tmp_path / "preds.csv"
    out_dir = tmp_path / "scores"
    pred_df.to_csv(pred_path, index=False)
    res = subprocess.run(
        [sys.executable, "-m", "evaluation_functions",
         "--gold", str(DEV_REF), "--predictions", str(pred_path), "--output-dir", str(out_dir)],
        cwd=OFFICIAL_REPO, capture_output=True, text=True,
    )
    assert res.returncode == 0, res.stderr
    return json.loads((out_dir / "scores.json").read_text())


@needs_official
@pytest.mark.parametrize("col", PRED_COLS)
@pytest.mark.parametrize("probs_file", PROB_FILES)
def test_local_matches_official_on_dev(probs_file, col, tmp_path):
    ref = pd.read_csv(DEV_REF)
    probs = pd.read_csv(ROOT / "results" / probs_file)
    pred_df = probs[["instance_id", col]].rename(columns={col: "label"})

    local = dico_metrics(ref, dict(zip(pred_df["instance_id"], pred_df["label"])))
    official = _official_scores(pred_df, tmp_path)

    for key in ("weighted_f1", "soft_cons", "hard_cons"):
        assert round(local[key], 4) == round(official[key], 4), key
        assert local[key] == pytest.approx(official[key], abs=1e-9), key
    assert local["n_pairs"] == official["consistency"]["reversible_pairs"] == 277
    assert local["soft_pairs"] == official["consistency"]["soft_consistent_pairs"]
    assert local["hard_pairs"] == official["consistency"]["hard_correct_pairs"]

    # The 4 README rows are reproduced from the saved probability files.
    expected = README_ROWS[(probs_file, col)]
    got = tuple(round(local[k], 4) for k in ("weighted_f1", "soft_cons", "hard_cons"))
    assert got == expected


@needs_official
def test_gold_as_prediction_is_perfect(tmp_path):
    ref = pd.read_csv(DEV_REF)
    m = dico_metrics(ref, dict(zip(ref["instance_id"], ref["label"])))
    assert (m["weighted_f1"], m["soft_cons"], m["hard_cons"]) == (1.0, 1.0, 1.0)
