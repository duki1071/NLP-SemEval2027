"""Tests for src/collect.py: run-name parsing, the lambda selection rule, aggregation, real-run integration."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.collect import aggregate, load_runs, parse_run_name, select_lambda, write_outputs

RUNS = Path(__file__).resolve().parents[1] / "results" / "runs"


def test_parse_run_name():
    assert parse_run_name("js_l0.5_f0_s13") == {"family": "js", "lambda": 0.5, "fold": 0, "seed": 13}
    assert parse_run_name("js_l0_f0_s2027")["lambda"] == 0.0
    assert parse_run_name("b0_random_s42") == {"family": "b0_random", "lambda": None, "fold": 0, "seed": 42}
    assert parse_run_name("b0_majority")["family"] == "b0_majority"
    assert parse_run_name("b1_lexlr")["family"] == "b1"
    for bad in ["js_l0.5_f0_s13.tmp", ".DS_Store", "js_l0.5_f0", "deberta_v3_base_fold0"]:
        assert parse_run_name(bad) is None


def _means(rows):
    return pd.DataFrame(rows, columns=["lambda", "n_seeds", "val_hard_cons_mean", "val_composite_mean"])


def test_select_highest_mean_val_hardcons():
    m = _means([(0.0, 3, 0.84, 0.90), (0.5, 3, 0.85, 0.80), (1.0, 3, 0.83, 0.95)])
    assert select_lambda(m) == 0.5


def test_tie_at_4_decimals_goes_to_composite():
    m = _means([(0.5, 3, 0.847656, 0.842310), (1.0, 3, 0.847661, 0.843189)])  # both round to 0.8477
    assert select_lambda(m) == 1.0


def test_full_tie_goes_to_smaller_lambda():
    m = _means([(1.0, 3, 0.85, 0.84), (0.1, 3, 0.85, 0.84), (0.5, 3, 0.85, 0.84)])
    assert select_lambda(m) == 0.1


def test_incomplete_lambdas_are_not_eligible():
    m = _means([(0.5, 2, 0.99, 0.99), (1.0, 3, 0.80, 0.80)])
    assert select_lambda(m) == 1.0
    with pytest.raises(ValueError):
        select_lambda(_means([(0.5, 2, 0.9, 0.9)]))


def test_aggregate_uses_sample_std_and_nan_for_single_run():
    df = pd.DataFrame({"dev_weighted_f1": [0.8, 0.9, 1.0], "dev_soft_cons": [1, 1, 1], "dev_hard_cons": [0, 0.5, 1]})
    a = aggregate(df)
    assert a["n_runs"] == 3 and a["weighted_f1_mean"] == pytest.approx(0.9)
    assert a["weighted_f1_std"] == pytest.approx(np.std([0.8, 0.9, 1.0], ddof=1))
    assert np.isnan(aggregate(df.iloc[:1])["hard_cons_std"])


@pytest.mark.skipif(not (RUNS / "js_l0_f0_s13").is_dir(), reason="grid runs not present")
def test_real_runs_main_table_matches_official_scores(tmp_path):
    runs = load_runs(RUNS)
    res = write_outputs(runs, tmp_path, RUNS)
    sel = json.loads((tmp_path / "lambda_selection.json").read_text())
    assert sel["selected_lambda"] == res["lambda"] and sel["uses_dev"] is False
    mt = pd.read_csv(tmp_path / "main_table.csv")
    assert list(mt["row"]) == ["B0", "B0", "B1", "B2", "B2", "JS", "JS"]
    # every grid row = mean of the 3 official scores.json values, computed independently here
    lam = res["lambda"]
    for i, (prefix, mode) in enumerate([("js_l0", "std"), ("js_l0", "sym"),
                                        (f"js_l{lam:g}", "std"), (f"js_l{lam:g}", "sym")], start=3):
        vals = [json.loads((RUNS / f"{prefix}_f0_s{s}" / f"official_scores_{mode}" / "scores.json").read_text())
                for s in (13, 42, 2027)]
        for k in ("weighted_f1", "soft_cons", "hard_cons"):
            assert mt.loc[i, f"{k}_mean"] == pytest.approx(np.mean([v[k] for v in vals]), abs=1e-6)
            assert mt.loc[i, f"{k}_std"] == pytest.approx(np.std([v[k] for v in vals], ddof=1), abs=1e-6)
    tex = (tmp_path / "main_table.tex").read_text()
    assert r"\textbf" not in tex and r"\caption{" in tex and "within one seed standard deviation" in tex
    sweep = pd.read_csv(tmp_path / "lambda_sweep.csv")
    assert len(sweep) == 24 and sweep["seed"].dtype.kind == "i"
