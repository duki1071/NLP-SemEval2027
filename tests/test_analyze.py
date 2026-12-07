"""Tests for src/analyze.py: pair categories, bootstrap metric math, error-sample safety, tagging summary."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analyze import (
    ERROR_CATEGORIES,
    PAIR_CATEGORIES,
    ensure_error_sample,
    pair_category,
    resample_weights,
    resampled_metrics,
    tagging_summary,
)
from src.metrics import ID2LABEL, LABEL2ID, dico_metrics, is_soft_consistent

ROOT = Path(__file__).resolve().parents[1]


def test_pair_categories_partition_all_16_combinations():
    cats = Counter(pair_category(i, j) for i in range(4) for j in range(4))
    assert cats == {"consistent": 3, "NEG-NEG": 1, "NEG + non-NEG": 6,
                    "same direction (FWD-FWD, BWD-BWD)": 2, "EQ + FWD/BWD": 4}
    for i in range(4):
        for j in range(4):  # agrees with the official SoftCons rule
            assert (pair_category(i, j) == "consistent") == is_soft_consistent(ID2LABEL[i], ID2LABEL[j])
    assert set(cats) - {"consistent"} == set(PAIR_CATEGORIES)


def test_resample_weights_are_multiplicities():
    w = resample_weights(50, 200, np.random.default_rng(0))
    assert w.shape == (200, 50) and (w.sum(1) == 50).all() and (w >= 0).all()


def test_unresampled_metrics_equal_dico_metrics():
    rng = np.random.default_rng(1)
    n_pairs, n_unpaired = 40, 15
    ids, rev, gold = [], [], []
    for k in range(n_pairs):
        g = rng.integers(0, 3)
        ids += [f"p{k}__original", f"p{k}__flipped"]
        rev += [f"p{k}__flipped", f"p{k}__original"]
        gold += [g, [0, 2, 1][g]]
    for k in range(n_unpaired):
        ids.append(f"u{k}__original"); rev.append(None); gold.append(3)
    gold = np.array(gold)
    pred = np.where(rng.random(len(gold)) < 0.7, gold, rng.integers(0, 4, len(gold)))
    ref = pd.DataFrame({"instance_id": ids, "reverse_pair_id": rev, "label": [ID2LABEL[g] for g in gold]})
    pairs = np.array([(2 * k, 2 * k + 1) for k in range(n_pairs)])
    got = resampled_metrics(pred, gold, pairs, np.ones((1, len(gold))), np.ones((1, n_pairs)))
    want = dico_metrics(ref, {i: ID2LABEL[p] for i, p in zip(ids, pred)})
    for k in ("weighted_f1", "soft_cons", "hard_cons"):
        assert got[k][0] == pytest.approx(want[k], abs=1e-12)


def _sample(final, llm):
    """category_a = author-reviewed final tag, category_b = LLM's initial tag."""
    return pd.DataFrame({"instance_id": [f"i{k}" for k in range(4)], "text1": ["x"] * 4, "text2": ["y"] * 4,
                         "gold": ["EQUIVALENCE"] * 4, "pred_b2": ["NEGATIVE_OTHER"] * 4,
                         "pred_best": ["EQUIVALENCE", "NEGATIVE_OTHER"] * 2, "category_a": final, "category_b": llm})


def test_tagging_summary_waits_until_every_row_is_tagged():
    cats = list(ERROR_CATEGORIES)
    assert tagging_summary(_sample(["", cats[1], cats[2], cats[3]], cats[:4])) is None


def test_tagging_summary_uses_reviewed_tag_and_lists_changes():
    cats = list(ERROR_CATEGORIES)
    s = tagging_summary(_sample([cats[0], cats[0], cats[1], cats[2]], [cats[0], cats[1], cats[1], cats[2]]))
    assert "kappa" not in s and s["fixed_by_best"] == 2
    pc = s["per_category"].set_index("category")
    assert pc.loc[cats[0], "n"] == 2 and pc.loc[cats[0], "fixed_by_best"] == 1 and pc.loc[cats[0], "n_llm_initial"] == 1
    assert pc["n"].sum() == 4 and pc["n_llm_initial"].sum() == 4
    assert s["n_changed_in_review"] == 1
    assert s["changed"].iloc[0][["instance_id", "llm_tag", "final_tag"]].tolist() == ["i1", cats[1], cats[0]]


def test_tagging_summary_rejects_unknown_category():
    cats = list(ERROR_CATEGORIES)
    with pytest.raises(ValueError):
        tagging_summary(_sample(["typo"] * 4, cats[:4]))
    with pytest.raises(ValueError):
        tagging_summary(_sample(cats[:4], ["typo"] * 4))


def test_code_categories_match_author_guideline():
    from src.analyze import categories_in_md
    md = ROOT / "results/analysis/error_categories.md"
    if not md.exists():
        pytest.skip("error_categories.md not present")
    assert categories_in_md(md) == list(ERROR_CATEGORIES)  # same names, same tie-break order


@pytest.mark.skipif(not (ROOT / "results/analysis/error_sample.csv").exists(), reason="error sample not present")
def test_committed_error_sample_is_fully_tagged_with_allowed_categories():
    s = pd.read_csv(ROOT / "results/analysis/error_sample.csv", keep_default_na=False)
    assert len(s) == 50 and s["category_a"].isin(list(ERROR_CATEGORIES)).all()
    assert s["category_b"].isin(list(ERROR_CATEGORIES)).all()


@pytest.mark.skipif(not (ROOT / "results/runs/js_l0_f0_s13").is_dir(), reason="grid runs not present")
def test_error_sample_is_never_overwritten(tmp_path):
    from src.analyze import load_predictions, load_reference
    ref = load_reference(ROOT / "SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv")
    preds = load_predictions(ROOT / "results/runs", ref)
    first = ensure_error_sample(ref, preds, tmp_path)
    assert len(first) == 50 and (first["gold"] != first["pred_b2"]).all()
    tagged = first.copy()
    tagged.loc[0, "category_a"] = list(ERROR_CATEGORIES)[0]
    tagged.to_csv(tmp_path / "error_sample.csv", index=False)
    again = ensure_error_sample(ref, preds, tmp_path)
    assert again.loc[0, "category_a"] == list(ERROR_CATEGORIES)[0]  # tags survive a rerun


@pytest.mark.skipif(not (ROOT / "results/runs/js_l1_f0_s13").is_dir(), reason="grid runs not present")
def test_neg_by_lambda_bookkeeping():
    from src.analyze import load_reference, load_std_by_lambda, neg_by_lambda
    ref = load_reference(ROOT / "SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv")
    df = neg_by_lambda(load_std_by_lambda(ROOT / "results/runs", ref), ref).set_index("lambda")
    base = df.loc["0", "pred_NEG"]
    for lam in ["0", "0.1", "0.5", "1"]:
        r = df.loc[lam]
        assert r[["pred_EQ", "pred_FWD", "pred_BWD", "pred_NEG"]].sum() == 3 * len(ref)
        assert r["NEG_on_paired"] + r["NEG_on_unpaired"] == r["pred_NEG"]
        assert r["pred_NEG"] == base + r["added_NEG"] - r["removed_NEG"]
        assert r["added_NEG_correct"] <= r["added_NEG"] and r["removed_NEG_were_correct"] <= r["removed_NEG"]
    assert df.loc["0", "added_NEG"] == 0 and df.loc["gold", "pred_NEG"] == 3 * (~ref["paired"]).sum()


# ---------------------------------------------------------------- R6b
def test_oracle_predictions_use_gold_neg_decision_only():
    from src.analyze import oracle_predictions
    probs = np.array([[0.1, 0.2, 0.3, 0.4],   # gold EQ: NEG has max prob, oracle must pick BWD (argmax of first 3)
                      [0.7, 0.1, 0.1, 0.1],   # gold NEG: always NEG
                      [0.2, 0.5, 0.2, 0.1]])  # gold FWD
    gold = np.array([LABEL2ID["EQUIVALENCE"], LABEL2ID["NEGATIVE_OTHER"], LABEL2ID["FORWARD_ENTAILMENT"]])
    assert list(oracle_predictions(probs, gold)) == [2, 3, 1]


def test_flip_outcome_and_error_types():
    from src.analyze import error_type, flip_outcome, item_error_type
    EQ, FWD, BWD, NEG_ = range(4)
    assert flip_outcome(EQ, NEG_, EQ) == "wrong->right"
    assert flip_outcome(EQ, EQ, NEG_) == "right->wrong"
    assert flip_outcome(EQ, FWD, NEG_) == "wrong->wrong"
    assert error_type(EQ, EQ) is None
    assert error_type(NEG_, FWD) == "non-NEG on unpaired"
    assert error_type(FWD, NEG_) == "NEG on paired" and error_type(FWD, BWD) == "wrong non-NEG on paired"
    assert item_error_type(FWD, [NEG_, NEG_]) == "NEG on paired" and item_error_type(FWD, [NEG_, EQ]) == "mixed"


def test_twin_index():
    from src.analyze import twin_index
    ref = pd.DataFrame({"instance_id": ["a", "b", "c"]})
    assert list(twin_index(ref, np.array([[0, 2]]))) == [2, -1, 0]


@pytest.mark.skipif(not (ROOT / "results/runs/js_l1_f0_s13").is_dir(), reason="grid runs not present")
def test_r6b_against_official_scores():
    from src.analyze import (load_predictions, load_reference, oracle_neg, oriented_pairs,
                             seed_agreement, sym_flips)
    runs = ROOT / "results/runs"
    ref = load_reference(ROOT / "SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv")
    preds = load_predictions(runs, ref)
    off = lambda run, mode: json.loads((runs / run / f"official_scores_{mode}" / "scores.json").read_text())
    orc = oracle_neg(runs, ref, preds).set_index("method")
    for key, prefix, mode in [("b2_std", "js_l0", "std"), ("b2_sym", "js_l0", "sym"), ("js_sym", "js_l1", "sym")]:
        for k in ("weighted_f1", "soft_cons", "hard_cons"):  # "actual" columns = official scores
            assert orc.loc[key, f"actual_{k}_mean"] == pytest.approx(
                np.mean([off(f"{prefix}_f0_s{s}", mode)[k] for s in (13, 42, 2027)]), abs=1e-12)
    assert (orc["oracle_weighted_f1_mean"] > orc["actual_weighted_f1_mean"]).all()
    assert orc.loc["b2_sym", "oracle_soft_cons_mean"] >= 0.99  # sym probs of twins are sigma-permutations

    sa = seed_agreement(preds, ref)
    official_errors = sum(round((1 - off(f"js_l0_f0_s{s}", "std")["classification"]["accuracy"]) * len(ref))
                          for s in (13, 42, 2027))
    assert sa["n_seeds_wrong"].sum() == official_errors
    assert ((sa["n_seeds_wrong"] > 0) == (sa["error_type"] != "")).all()

    flips = sym_flips(preds, ref, oriented_pairs(ref))
    n_diff = sum(int((pd.read_csv(runs / f"js_l0_f0_s{s}" / "dev_probs_full.csv").eval("pred_std != pred_sym")).sum())
                 for s in (13, 42, 2027))
    assert len(flips) == n_diff


@pytest.mark.skipif(not (ROOT / "results/runs/js_l1_f0_s13").is_dir(), reason="grid runs not present")
def test_neg_by_lambda_per_seed_matches_aggregate():
    from src.analyze import load_reference, load_std_by_lambda, neg_by_lambda, neg_by_lambda_per_seed
    ref = load_reference(ROOT / "SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv")
    by_lam = load_std_by_lambda(ROOT / "results/runs", ref)
    agg = neg_by_lambda(by_lam, ref).set_index("lambda")
    per = neg_by_lambda_per_seed(by_lam, ref)
    assert len(per) == 9 and set(per["seed"]) == {13, 42, 2027}
    for lam, g in per.groupby("lambda"):
        # per-seed changes sum to the aggregate change (summed over seeds) vs lambda = 0
        assert g["net_change_NEG"].sum() == agg.loc[lam, "pred_NEG"] - agg.loc["0", "pred_NEG"]
        assert g["net_change_NEG"].sum() == agg.loc[lam, "added_NEG"] - agg.loc[lam, "removed_NEG"]
        assert g["change_NEG_on_paired"].sum() == agg.loc[lam, "NEG_on_paired"] - agg.loc["0", "NEG_on_paired"]


def test_export_paper_copies_tables_and_figures(tmp_path):
    from src.analyze import EXPORT_SOURCES, export_paper
    root = tmp_path / "repo"
    for d in EXPORT_SOURCES:
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "results/main_table.tex").write_text("t")
    (root / "results/analysis/fig_a.pdf").write_bytes(b"%PDF")
    (root / "results/analysis/fig_a.png").write_bytes(b"png")  # not exported
    m = export_paper(tmp_path / "paper", root)
    assert sorted(m["file"]) == ["figs/fig_a.pdf", "tables/main_table.tex"]
    assert (tmp_path / "paper/tables/main_table.tex").read_text() == "t"
    assert not (tmp_path / "paper/figs/fig_a.png").exists()
    (root / "results/data_stats/main_table.tex").write_text("clash")
    with pytest.raises(ValueError):
        export_paper(tmp_path / "paper", root)
