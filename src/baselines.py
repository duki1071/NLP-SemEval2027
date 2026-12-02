"""R3 baselines: B0 (majority label, uniform random) and B1 (lexical-feature logistic regression).

Run from the repo root:  python -m src.baselines

Data protocol (same as the fold-0 grid runs):
- train = folds 1-4 of splits/track1_train_5fold.csv; validation = fold 0 (all selection happens here);
- dev inputs = participant_labeled.csv with its label column DROPPED; dev gold = reference.csv only.

Outputs, in the grid-run layout so R5 can collect them, under results/runs/<name>/:
  run_summary.json, dev_probs_full.csv, dev_pred_std.csv, official_scores_std/{scores.json,scores.txt}
  B1 additionally: dev_pred_sym.csv, official_scores_sym/ (symmetric test-time averaging),
  b1_coefficients.{csv,tex}, b1_tuning.csv, b1_per_label.{csv,tex}.
B0 has no input-dependent model, so it has std outputs only (run_summary.json: "modes": ["std"]).
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data_audit import lexical_features
from src.metrics import ID2LABEL, LABEL2ID, LABELS, PERM_IDX, dico_metrics
from src.official import DEV_INPUT, DEV_REF, official_score
from src.plot_style import LABEL_SHORT
from src.tables import save_table

B1_FEATURES = ["jaccard", "len_diff", "t2_in_t1", "t1_in_t2", "shared"]
C_GRID = (0.01, 0.1, 1.0, 10.0)
RANDOM_SEEDS = (13, 42, 2027)
VAL_FOLD = 0
SELECTION_RULE = ("max fold-0 val std composite = 0.5 * (weighted_f1 + hard_cons) (src/metrics.py); "
                  "ties -> first in C_GRID (smaller C)")


# ---------------------------------------------------------------- data
def load_data(split_csv: str, dev_input: str | Path = DEV_INPUT, dev_ref: str | Path = DEV_REF,
              val_fold: int = VAL_FOLD):
    """Return (train, val, dev_x, dev_gold).

    dev_x has only instance_id/text1/text2 (participant file, label dropped);
    dev_gold has instance_id/label/reverse_pair_id from reference.csv.
    """
    folds = pd.read_csv(split_csv)
    train = folds[folds["fold"] != val_fold].reset_index(drop=True)
    val = folds[folds["fold"] == val_fold].reset_index(drop=True)
    dev_x = pd.read_csv(dev_input)[["instance_id", "text1", "text2"]]
    dev_gold = pd.read_csv(dev_ref)[["instance_id", "label", "reverse_pair_id"]]
    assert set(dev_x["instance_id"]) == set(dev_gold["instance_id"]), "dev input/reference ids differ"
    return train, val, dev_x, dev_gold


def feature_matrix(df: pd.DataFrame, swap: bool = False) -> np.ndarray:
    """B1 features (B1_FEATURES order) of (text1, text2), or of (text2, text1) if `swap`."""
    a, b = (df["text2"], df["text1"]) if swap else (df["text1"], df["text2"])
    rows = [lexical_features(x, y) for x, y in zip(a, b)]
    return np.array([[float(r[f]) for f in B1_FEATURES] for r in rows])


# ---------------------------------------------------------------- prediction helpers
def sym_probs(p_fwd: np.ndarray, p_rev: np.ndarray) -> np.ndarray:
    """Symmetric test-time averaging, as in train_baseline.predict_probs: 0.5 * (p(t1,t2) + sigma(p(t2,t1)))."""
    return 0.5 * (p_fwd + p_rev[:, PERM_IDX])


def to_labels(pred_ids) -> list[str]:
    return [ID2LABEL[int(i)] for i in pred_ids]


def probs_frame(ids, pred_std, p_std, pred_sym=None, p_sym=None) -> pd.DataFrame:
    """dev_probs_full.csv layout of the grid runs (sym columns only if given)."""
    out = {"instance_id": list(ids), "pred_std": pred_std}
    if pred_sym is not None:
        out["pred_sym"] = pred_sym
    for j, lab in enumerate(LABELS):
        out[f"p_std_{lab}"] = p_std[:, j]
    if p_sym is not None:
        for j, lab in enumerate(LABELS):
            out[f"p_sym_{lab}"] = p_sym[:, j]
    return pd.DataFrame(out)


def majority_label(train: pd.DataFrame) -> tuple[str, dict]:
    """Most frequent training label; ties broken by LABELS order (EQ, FWD, BWD, NEG)."""
    counts = {lab: int((train["label"] == lab).sum()) for lab in LABELS}
    best = max(counts.values())
    return next(lab for lab in LABELS if counts[lab] == best), counts


def uniform_random(n: int, seed: int, stream: int) -> np.ndarray:
    """Uniform random label ids; `stream` separates val (0) and dev (1) draws for the same seed."""
    return np.random.default_rng([seed, stream]).integers(0, len(LABELS), size=n)


def fit_lr(X: np.ndarray, y: np.ndarray, C: float):
    """Standardize features, then multinomial logistic regression (lbfgs)."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X, y)


def predict_lr(model, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(p_std, p_sym) for every row of df; columns in LABELS order."""
    assert list(model.classes_) == list(range(len(LABELS)))
    p_std = model.predict_proba(feature_matrix(df))
    p_rev = model.predict_proba(feature_matrix(df, swap=True))
    return p_std, sym_probs(p_std, p_rev)


# ---------------------------------------------------------------- writing runs
def environment() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = None
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "gpu": None, "git_commit": commit or None}


def write_run(out_root: Path, name: str, probs: pd.DataFrame, dev_gold: pd.DataFrame, summary: dict) -> dict:
    """Write one run in the grid layout, score each mode officially, check src/metrics.py agrees.

    Returns {mode: official scores.json}.
    """
    run_dir = out_root / name
    run_dir.mkdir(parents=True, exist_ok=True)
    probs.to_csv(run_dir / "dev_probs_full.csv", index=False)
    scores = {}
    for mode in summary["modes"]:
        pred = probs[["instance_id", f"pred_{mode}"]].rename(columns={f"pred_{mode}": "label"})
        pred_path = run_dir / f"dev_pred_{mode}.csv"
        pred.to_csv(pred_path, index=False)
        off = official_score(pred_path, run_dir / f"official_scores_{mode}")
        local = dico_metrics(dev_gold, dict(zip(pred["instance_id"], pred["label"])))
        for k in ("weighted_f1", "soft_cons", "hard_cons"):
            assert abs(local[k] - off[k]) < 1e-9, f"{name}/{mode}: local {k} != official"
        scores[mode] = off
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return scores


def _summary(method: str, description: str, args: dict, modes: list[str], t0: float, **extra) -> dict:
    return {"method": method, "description": description, "args": args, "modes": modes, **extra,
            "runtime_sec": {"total": round(time.time() - t0, 2)}, "env": environment()}


# ---------------------------------------------------------------- B0
def run_b0(train, val, dev_x, dev_gold, out_root: Path) -> dict:
    """Majority label and uniform random (3 seeds). Returns {run name: scores}."""
    results = {}
    t0 = time.time()
    maj, counts = majority_label(train)
    tie = [lab for lab in LABELS if counts[lab] == counts[maj]]
    p = np.zeros((len(dev_x), len(LABELS)))
    p[:, LABEL2ID[maj]] = 1.0
    val_m = dico_metrics(val, {i: maj for i in val["instance_id"]})
    summary = _summary(
        "b0_majority", "constant prediction of the most frequent training label (folds 1-4)",
        {"train_folds": [1, 2, 3, 4], "val_fold": VAL_FOLD, "tie_break": "LABELS order (EQ, FWD, BWD, NEG)"},
        ["std"], t0, majority_label=maj, train_label_counts=counts, tied_labels=tie,
        best_val_std=val_m)
    results["b0_majority"] = write_run(out_root, "b0_majority",
                                       probs_frame(dev_x["instance_id"], [maj] * len(dev_x), p), dev_gold, summary)

    for seed in RANDOM_SEEDS:
        t0 = time.time()
        name = f"b0_random_s{seed}"
        dev_pred = to_labels(uniform_random(len(dev_x), seed, stream=1))
        val_pred = to_labels(uniform_random(len(val), seed, stream=0))
        val_m = dico_metrics(val, dict(zip(val["instance_id"], val_pred)))
        summary = _summary(
            name, "uniform random label per item",
            {"seed": seed, "rng": "numpy default_rng([seed, stream]); stream 0 = val, 1 = dev",
             "val_fold": VAL_FOLD}, ["std"], t0, best_val_std=val_m)
        p = np.full((len(dev_x), len(LABELS)), 1.0 / len(LABELS))
        results[name] = write_run(out_root, name, probs_frame(dev_x["instance_id"], dev_pred, p), dev_gold, summary)
    return results


# ---------------------------------------------------------------- B1
def tune_b1(train, val) -> tuple[float, list[dict]]:
    """Fit on folds 1-4 for each C, evaluate on fold 0; return (best C, tuning log)."""
    X, y = feature_matrix(train), train["label"].map(LABEL2ID).to_numpy()
    log = []
    for C in C_GRID:
        model = fit_lr(X, y, C)
        p_std, p_sym = predict_lr(model, val)
        m_std = dico_metrics(val, dict(zip(val["instance_id"], to_labels(p_std.argmax(1)))))
        m_sym = dico_metrics(val, dict(zip(val["instance_id"], to_labels(p_sym.argmax(1)))))
        log.append({"C": C, "val_std": m_std, "val_sym": m_sym})
    best = max(log, key=lambda r: r["val_std"]["composite"])  # max() keeps the first of ties
    return best["C"], log


def coefficient_table(model) -> pd.DataFrame:
    """Per-label intercept and coefficients, on standardized features and in raw feature units."""
    scaler, lr = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    rows = []
    for k, lab in enumerate(LABELS):
        coef_std = lr.coef_[k]
        coef_raw = coef_std / scaler.scale_
        icpt_raw = lr.intercept_[k] - float(np.sum(coef_std * scaler.mean_ / scaler.scale_))
        rows.append({"units": "standardized", "label": lab, "intercept": lr.intercept_[k],
                     **dict(zip(B1_FEATURES, coef_std))})
        rows.append({"units": "raw", "label": lab, "intercept": icpt_raw, **dict(zip(B1_FEATURES, coef_raw))})
    df = pd.DataFrame(rows).sort_values(["units", "label"], key=lambda s: s.map(
        {u: i for i, u in enumerate(["standardized", "raw"] + LABELS)})).reset_index(drop=True)
    return df.round(6)


def per_label_table(scores: dict) -> pd.DataFrame:
    rows = []
    for mode, sc in scores.items():
        for lab in LABELS:
            m = sc["classification"]["per_label"][lab]
            rows.append({"mode": mode, "label": LABEL_SHORT[lab], "precision": m["precision"],
                         "recall": m["recall"], "f1": m["f1"], "support": m["support"], "predicted": m["predicted"]})
    return pd.DataFrame(rows).round(4)


def run_b1(train, val, dev_x, dev_gold, out_root: Path) -> dict:
    """Tune C on fold 0, then predict dev with the folds 1-4 model at the selected C."""
    t0 = time.time()
    best_C, log = tune_b1(train, val)
    model = fit_lr(feature_matrix(train), train["label"].map(LABEL2ID).to_numpy(), best_C)
    p_std, p_sym = predict_lr(model, dev_x)
    probs = probs_frame(dev_x["instance_id"], to_labels(p_std.argmax(1)), p_std,
                        to_labels(p_sym.argmax(1)), p_sym)
    best = next(r for r in log if r["C"] == best_C)
    summary = _summary(
        "b1_lexlr", "multinomial logistic regression on lexical features (src/data_audit.lexical_features)",
        {"features": B1_FEATURES, "C_grid": list(C_GRID), "solver": "lbfgs (multinomial)", "max_iter": 5000,
         "class_weight": None, "standardize": True, "train_folds": [1, 2, 3, 4], "val_fold": VAL_FOLD},
        ["std", "sym"], t0, tuning=log, best_C=best_C, selection_rule=SELECTION_RULE,
        best_val_std=best["val_std"], best_val_sym=best["val_sym"])
    run_dir = out_root / "b1_lexlr"
    scores = write_run(out_root, "b1_lexlr", probs, dev_gold, summary)

    coefs = coefficient_table(model)
    std = coefs[coefs["units"] == "standardized"].drop(columns="units").copy()
    std["label"] = std["label"].map(LABEL_SHORT)
    save_table(std, run_dir / "b1_coefficients", csv_df=coefs,
               formats={c: "{:.3f}" for c in ["intercept"] + B1_FEATURES},
               col_names=["Label", "Intercept", "Jaccard", "len diff", "t2 in t1", "t1 in t2", "shared"])
    pd.DataFrame([{"C": r["C"], **{f"val_{m}_{k}": r[f"val_{m}"][k] for m in ("std", "sym")
                                   for k in ("weighted_f1", "soft_cons", "hard_cons", "composite")}}
                  for r in log]).round(4).to_csv(run_dir / "b1_tuning.csv", index=False)
    pl = per_label_table(scores)
    save_table(pl, run_dir / "b1_per_label", formats={c: "{:.3f}" for c in ["precision", "recall", "f1"]})
    return {"b1_lexlr": scores}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split_csv", default="splits/track1_train_5fold.csv")
    ap.add_argument("--out_root", default="results/runs")
    args = ap.parse_args()

    train, val, dev_x, dev_gold = load_data(args.split_csv)
    out_root = Path(args.out_root)
    results = {**run_b0(train, val, dev_x, dev_gold, out_root), **run_b1(train, val, dev_x, dev_gold, out_root)}

    print(f"{'run':18s} {'mode':4s} {'F1':>7s} {'Soft':>7s} {'Hard':>7s}   (official scorer, dev)")
    for name, by_mode in results.items():
        for mode, sc in by_mode.items():
            print(f"{name:18s} {mode:4s} {sc['weighted_f1']:7.4f} {sc['soft_cons']:7.4f} {sc['hard_cons']:7.4f}")


if __name__ == "__main__":
    main()
