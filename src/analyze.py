"""R6 error analysis on dev. Everything is read from results/runs/ (no GPU).

Run from the repo root:  python -m src.analyze          (all items)
                         python -m src.analyze --n_boot 2000   (faster bootstrap, for a quick look)
Outputs go to results/analysis/.

Methods compared (fixed): B1 (lexical LR, 1 run), B2 std (lambda 0), B2 + sym (lambda 0, symmetric
test-time averaging), JS (lambda 1) + sym. Neural methods have seeds 13, 42, 2027.
Dev gold labels come only from the official reference.csv.

Items:
 1. confusion matrices (counts summed over seeds): B2 std vs JS + sym side by side + difference
 2. reversible-pair prediction breakdown, official SoftCons rule (summed over seeds)
 3. paired/unpaired x predicted-NEG table
 4. accuracy by Jaccard-overlap quartile (value-quantile bins on dev)
 5. lambda trade-off figure (dev, mean +/- 1 SD over seeds; from results/lambda_sweep_summary.csv)
 6. error_sample.csv: 50 random B2 std seed-13 dev errors (sample seed 42) for manual tagging;
    once both category columns are filled: Cohen's kappa, per-category counts, how many JS + sym fixes
 7. paired bootstrap (items for F1, reversible pairs for SoftCons/HardCons), per seed:
    B2 + sym vs B2 std, and JS + sym vs B2 + sym; 95% percentile CIs
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import cohen_kappa_score

from src.data_audit import lexical_features
from src.metrics import ID2LABEL, LABEL2ID, LABELS, PERM_IDX, dico_metrics
from src.official import DEV_REF
from src.plot_style import LABEL_SHORT, TEXT_PRIMARY, TEXT_SECONDARY, apply_style, plt, save_fig
from src.tables import save_table

SEEDS = (13, 42, 2027)
JS_LAMBDA = 1.0  # fixed for R6; must equal the validation-selected lambda in results/lambda_selection.json
NEG = LABEL2ID["NEGATIVE_OTHER"]
SHORT = [LABEL_SHORT[l] for l in LABELS]

METHODS = {
    "b1": {"name": "B1 (lexical LR)", "tex": "B1 (lexical LR)", "runs": ["b1_lexlr"], "col": "pred_std"},
    "b2_std": {"name": "B2 std", "tex": "B2 std", "runs": [f"js_l0_f0_s{s}" for s in SEEDS], "col": "pred_std"},
    "b2_sym": {"name": "B2 + sym", "tex": "B2 + sym", "runs": [f"js_l0_f0_s{s}" for s in SEEDS], "col": "pred_sym"},
    "js_sym": {"name": "JS (λ=1) + sym", "tex": r"JS ($\lambda{=}1$) + sym",
               "runs": [f"js_l1_f0_s{s}" for s in SEEDS], "col": "pred_sym"},
}
# Colour-blind-safe method colours: the three neural methods use aqua / blue / orange, which pass the
# dataviz validator under ALL pairs (light mode: CVD dE >= 12.6, normal-vision dE >= 23.0); no 4-hue set
# with blue + orange passes all pairs, so the lexical baseline B1 is neutral dark grey (differs by lightness).
# Markers (lines) and hatches (bars) are a second, colour-free encoding.
METHOD_COLORS = {"b1": "#555555", "b2_std": "#00b894", "b2_sym": "#257de0", "js_sym": "#f47230"}
METHOD_MARKERS = {"b1": "D", "b2_std": "o", "b2_sym": "s", "js_sym": "^"}
METHOD_HATCHES = {"b1": "", "b2_std": "////", "b2_sym": "....", "js_sym": "xxxx"}
LAMBDAS = (0.0, 0.1, 0.5, 1.0)
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # sequential blue ramp
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#efefef", "#ec4647"])

PAIR_CATEGORIES = ["NEG-NEG", "NEG + non-NEG", "same direction (FWD-FWD, BWD-BWD)", "EQ + FWD/BWD"]
CONTRASTS = [("b2_sym", "b2_std"), ("js_sym", "b2_sym")]  # (A, B): difference A - B
BOOT_METRICS = ("weighted_f1", "soft_cons", "hard_cons")
ERROR_CATEGORIES = {
    "NEG/entailment boundary": "gold and prediction disagree on whether any entailment holds (NEG vs EQ/FWD/BWD); "
                               "the phrases are related, but too loosely or too strongly to count.",
    "lexical paraphrase": 'the label hinges on recognizing synonyms or rewordings (e.g. "image" / "photo").',
    "world knowledge": 'the label needs facts not stated in the text (e.g. "Pakistan jailbreak" / "Taliban prison break").',
    "quantities/numbers": "the error involves numbers, quantifiers, units or currency.",
    "function-word/preposition convention": "the difference is in prepositions, articles or other function words, and "
                                            'the label follows an annotation convention (e.g. "in hospital" / "inside a hospital facility").',
    "suspected annotation noise": "the gold label itself looks wrong or arbitrary.",
    "morphology/tense": 'the difference is inflection, tense, aspect or number (e.g. "are playing" / "plays").',
}


# ---------------------------------------------------------------- data
def load_reference(ref_path: str | Path = DEV_REF) -> pd.DataFrame:
    """Dev reference (labels, texts, pairing) plus `paired`, `jaccard`, integer `gold`."""
    ref = pd.read_csv(ref_path)
    ref["paired"] = ref["reverse_pair_id"].notna()
    ref["jaccard"] = [lexical_features(a, b)["jaccard"] for a, b in zip(ref["text1"], ref["text2"])]
    ref["gold"] = ref["label"].map(LABEL2ID)
    return ref


def oriented_pairs(ref: pd.DataFrame) -> np.ndarray:
    """(index of __original item, index of its __flipped twin) for every reversible pair, shape (P, 2)."""
    pos = {iid: i for i, iid in enumerate(ref["instance_id"])}
    pairs = [(i, pos[rid]) for i, (iid, rid) in enumerate(zip(ref["instance_id"], ref["reverse_pair_id"]))
             if isinstance(rid, str) and iid.endswith("__original")]
    out = np.array(pairs, dtype=int)
    assert all(ref["instance_id"].iloc[j].endswith("__flipped") for j in out[:, 1])
    return out


def load_predictions(runs_dir: Path, ref: pd.DataFrame) -> dict[str, list[tuple[int | None, np.ndarray]]]:
    """method -> [(seed or None, predicted label ids aligned to ref rows)]."""
    out = {}
    for key, spec in METHODS.items():
        runs = []
        for run in spec["runs"]:
            p = pd.read_csv(runs_dir / run / "dev_probs_full.csv").set_index("instance_id")[spec["col"]]
            seed = int(run.rsplit("_s", 1)[1]) if "_s" in run else None
            runs.append((seed, p.loc[ref["instance_id"]].map(LABEL2ID).to_numpy()))
        out[key] = runs
    return out


def check_lambda(results_dir: Path) -> None:
    sel = json.loads((results_dir / "lambda_selection.json").read_text())["selected_lambda"]
    if sel != JS_LAMBDA:
        raise ValueError(f"JS_LAMBDA={JS_LAMBDA} but the validation-selected lambda is {sel}")


# ---------------------------------------------------------------- 1. confusion
def confusion(gold: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """4x4 counts, rows = gold, columns = predicted (LABELS order)."""
    return np.bincount(gold * 4 + pred, minlength=16).reshape(4, 4)


def confusions(preds, ref) -> dict[str, np.ndarray]:
    return {k: sum(confusion(ref["gold"].to_numpy(), p) for _, p in runs) for k, runs in preds.items()}


def _heatmap(ax, m, cmap, vmin, vmax, title, signed=False):
    ax.imshow(m, cmap=cmap, vmin=vmin, vmax=vmax)
    for i in range(4):
        for j in range(4):
            v = m[i, j]
            dark = (not signed and v > 0.55 * vmax) or (signed and abs(v) > 0.6 * vmax)
            ax.text(j, i, f"{v:+d}" if signed else f"{v:d}", ha="center", va="center", fontsize=8,
                    color="white" if dark else TEXT_PRIMARY)
    ax.set_xticks(range(4), SHORT)
    ax.set_yticks(range(4), SHORT)
    ax.set_xlabel("predicted")
    ax.set_title(title)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def write_confusions(conf, preds, out: Path) -> None:
    for k, m in conf.items():
        df = pd.DataFrame(m, index=SHORT, columns=SHORT).rename_axis("gold \\ predicted").reset_index()
        df.to_csv(out / f"confusion_{k}.csv", index=False)
    diff = conf["js_sym"] - conf["b2_std"]
    pd.DataFrame(diff, index=SHORT, columns=SHORT).rename_axis("gold \\ predicted").reset_index() \
        .to_csv(out / "confusion_diff_js_sym_minus_b2_std.csv", index=False)

    cmap = LinearSegmentedColormap.from_list("blues", ["#ffffff"] + BLUES)
    n = len(preds["b2_std"])

    # main: B2 std vs B2 + sym (same models, only symmetric inference differs)
    vmax = max(conf["b2_std"].max(), conf["b2_sym"].max())
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.6))
    _heatmap(axes[0], conf["b2_std"], cmap, 0, vmax, f"B2 std (sum of {n} seeds)")
    _heatmap(axes[1], conf["b2_sym"], cmap, 0, vmax, f"B2 + sym (sum of {n} seeds)")
    axes[0].set_ylabel("gold")
    fig.tight_layout()
    save_fig(fig, out / "fig_confusion")

    # appendix: B2 std vs JS (lambda=1) + sym, with the difference panel
    vmax = max(conf["b2_std"].max(), conf["js_sym"].max())
    dmax = max(1, np.abs(diff).max())
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6))
    _heatmap(axes[0], conf["b2_std"], cmap, 0, vmax, f"B2 std (sum of {n} seeds)")
    _heatmap(axes[1], conf["js_sym"], cmap, 0, vmax, f"JS (λ=1) + sym (sum of {n} seeds)")
    _heatmap(axes[2], diff, DIVERGING, -dmax, dmax, "difference (JS + sym − B2 std)", signed=True)
    axes[0].set_ylabel("gold")
    fig.tight_layout()
    save_fig(fig, out / "fig_confusion_js_appendix")


# ---------------------------------------------------------------- 2. pair breakdown
def pair_category(p_orig: int, p_flip: int) -> str:
    """'consistent' (official SoftCons) or one of PAIR_CATEGORIES."""
    if p_orig != NEG and PERM_IDX[p_orig] == p_flip:
        return "consistent"
    if p_orig == NEG and p_flip == NEG:
        return "NEG-NEG"
    if NEG in (p_orig, p_flip):
        return "NEG + non-NEG"
    if p_orig == p_flip:  # FWD-FWD or BWD-BWD (EQ-EQ is consistent)
        return "same direction (FWD-FWD, BWD-BWD)"
    return "EQ + FWD/BWD"


def pair_breakdown(preds, pairs) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(long table of (pred original, pred flipped) counts summed over runs, per-method category summary)."""
    long_rows, sum_rows = [], []
    for k, runs in preds.items():
        m = sum(np.bincount(p[pairs[:, 0]] * 4 + p[pairs[:, 1]], minlength=16).reshape(4, 4) for _, p in runs)
        n_pred = len(pairs) * len(runs)
        cats = dict.fromkeys(["consistent"] + PAIR_CATEGORIES, 0)
        for i in range(4):
            for j in range(4):
                cat = pair_category(i, j)
                cats[cat] += int(m[i, j])
                long_rows.append({"method": k, "pred_original": SHORT[i], "pred_flipped": SHORT[j],
                                  "count": int(m[i, j]), "n_runs": len(runs), "category": cat})
        row = {"method": k, "n_runs": len(runs), "pair_predictions": n_pred,
               "inconsistent": n_pred - cats["consistent"], **cats}
        row.update({f"pct_{c}": 100 * v / n_pred for c, v in cats.items()})
        sum_rows.append(row)
    return pd.DataFrame(long_rows), pd.DataFrame(sum_rows)


def write_pair_breakdown(long, summ, out: Path) -> None:
    long.to_csv(out / "pair_breakdown.csv", index=False)
    summ.round(3).to_csv(out / "pair_breakdown_summary.csv", index=False)
    tex = pd.DataFrame({"Method": [METHODS[k]["tex"] for k in summ["method"]], "runs": summ["n_runs"],
                        "pairs": summ["pair_predictions"]})
    for c in ["consistent"] + PAIR_CATEGORIES:
        tex[c] = [f"{n} ({p:.1f}\\%)" for n, p in zip(summ[c], summ[f"pct_{c}"])]
    save_table(tex, out / "pair_breakdown_summary", csv_df=summ.round(3),
               formats={c: str for c in ["Method", "consistent"] + PAIR_CATEGORIES}, col_align="lrrccccc",
               col_names=["Method", "runs", "pair preds", "consistent", "NEG--NEG", "NEG + non-NEG",
                          "FWD--FWD / BWD--BWD", "EQ + FWD/BWD"], escape_headers=False)

    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    x = np.arange(len(PAIR_CATEGORIES))
    w = 0.2
    for i, k in enumerate(summ["method"]):
        vals = summ.loc[summ["method"] == k, [f"pct_{c}" for c in PAIR_CATEGORIES]].to_numpy()[0]
        ax.bar(x + (i - 1.5) * w, vals, width=w * 0.9, color=METHOD_COLORS[k], hatch=METHOD_HATCHES[k],
               edgecolor="white", linewidth=0.8, label=METHODS[k]["name"])
    ax.set_xticks(x, ["NEG–NEG", "NEG + non-NEG", "FWD–FWD /\nBWD–BWD", "EQ + FWD/BWD"])
    ax.set_ylabel("% of reversible-pair\npredictions (inconsistent)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save_fig(fig, out / "fig_pair_breakdown")


# ---------------------------------------------------------------- 3. paired/unpaired x NEG
def neg_structure(preds, ref) -> pd.DataFrame:
    """Per method (summed over runs): NEG predictions on paired vs unpaired items, and error types."""
    paired = ref["paired"].to_numpy()
    gold = ref["gold"].to_numpy()
    rows = []
    for k, runs in preds.items():
        c = dict(paired_items=0, paired_pred_NEG=0, unpaired_items=0, unpaired_pred_nonNEG=0,
                 errors=0, err_wrong_nonNEG_on_paired=0)
        for _, p in runs:
            c["paired_items"] += int(paired.sum())
            c["paired_pred_NEG"] += int((paired & (p == NEG)).sum())
            c["unpaired_items"] += int((~paired).sum())
            c["unpaired_pred_nonNEG"] += int((~paired & (p != NEG)).sum())
            c["errors"] += int((p != gold).sum())
            c["err_wrong_nonNEG_on_paired"] += int((paired & (p != NEG) & (p != gold)).sum())
        # On dev, paired <=> gold != NEG (R2), so both NEG-boundary counts are errors.
        rows.append({"method": k, "n_runs": len(runs), **c,
                     "pct_paired_pred_NEG": 100 * c["paired_pred_NEG"] / c["paired_items"],
                     "pct_unpaired_pred_nonNEG": 100 * c["unpaired_pred_nonNEG"] / c["unpaired_items"],
                     "pct_errors_NEG_boundary": 100 * (c["paired_pred_NEG"] + c["unpaired_pred_nonNEG"]) / c["errors"]})
    return pd.DataFrame(rows)


def write_neg_structure(df, out: Path) -> None:
    tex = pd.DataFrame({
        "Method": [METHODS[k]["tex"] for k in df["method"]], "runs": df["n_runs"],
        "NEG on paired": [f"{n} / {d} ({p:.1f}\\%)" for n, d, p in
                          zip(df["paired_pred_NEG"], df["paired_items"], df["pct_paired_pred_NEG"])],
        "non-NEG on unpaired": [f"{n} / {d} ({p:.1f}\\%)" for n, d, p in
                                zip(df["unpaired_pred_nonNEG"], df["unpaired_items"], df["pct_unpaired_pred_nonNEG"])],
        "wrong non-NEG on paired": df["err_wrong_nonNEG_on_paired"],
        "errors": df["errors"],
        "NEG-boundary share": [f"{p:.1f}\\%" for p in df["pct_errors_NEG_boundary"]],
    })
    save_table(tex, out / "neg_structure", csv_df=df.round(3),
               formats={c: str for c in ["Method", "NEG on paired", "non-NEG on unpaired", "NEG-boundary share"]},
               col_align="lrccrrr")


# ---------------------------------------------------------------- 3b. NEG predictions vs lambda (std)
def load_std_by_lambda(runs_dir: Path, ref: pd.DataFrame) -> dict[float, dict[int, np.ndarray]]:
    """lambda -> seed -> standard-inference predictions (label ids, ref order)."""
    out = {}
    for lam in LAMBDAS:
        out[lam] = {}
        for s in SEEDS:
            p = pd.read_csv(runs_dir / f"js_l{lam:g}_f0_s{s}" / "dev_probs_full.csv").set_index("instance_id")["pred_std"]
            out[lam][s] = p.loc[ref["instance_id"]].map(LABEL2ID).to_numpy()
    return out


def neg_by_lambda(by_lam: dict, ref: pd.DataFrame) -> pd.DataFrame:
    """Per lambda (std inference, summed over seeds): predicted totals per label, NEG on paired/unpaired
    items, and NEG predictions added/removed relative to lambda = 0 with the same seed."""
    gold, paired = ref["gold"].to_numpy(), ref["paired"].to_numpy()
    rows = [{"lambda": "gold", **{f"pred_{s}": int((gold == i).sum()) * len(SEEDS) for i, s in enumerate(SHORT)},
             "NEG_on_paired": 0, "NEG_on_unpaired": int((~paired).sum()) * len(SEEDS)}]
    for lam in LAMBDAS:
        r = {"lambda": f"{lam:g}", **{f"pred_{s}": 0 for s in SHORT}, "NEG_on_paired": 0, "NEG_on_unpaired": 0,
             "added_NEG": 0, "added_NEG_correct": 0, "removed_NEG": 0, "removed_NEG_were_correct": 0}
        for s in SEEDS:
            p, p0 = by_lam[lam][s], by_lam[0.0][s]
            for i, name in enumerate(SHORT):
                r[f"pred_{name}"] += int((p == i).sum())
            r["NEG_on_paired"] += int((paired & (p == NEG)).sum())
            r["NEG_on_unpaired"] += int((~paired & (p == NEG)).sum())
            added, removed = (p == NEG) & (p0 != NEG), (p != NEG) & (p0 == NEG)
            r["added_NEG"] += int(added.sum())
            r["added_NEG_correct"] += int((added & (gold == NEG)).sum())
            r["removed_NEG"] += int(removed.sum())
            r["removed_NEG_were_correct"] += int((removed & (gold == NEG)).sum())
        r["net_correct_NEG"] = r["added_NEG_correct"] - r["removed_NEG_were_correct"]
        rows.append(r)
    df = pd.DataFrame(rows)
    count_cols = [c for c in df.columns if c != "lambda"]
    df[count_cols] = df[count_cols].astype("Int64")  # the gold row has no added/removed counts
    return df


def write_neg_by_lambda(df: pd.DataFrame, out: Path) -> None:
    def frac(n, k):
        return "--" if pd.isna(n) else f"{int(n)} ({int(k)} correct)"
    tex = pd.DataFrame({
        "lambda": df["lambda"], **{s: df[f"pred_{s}"] for s in SHORT},
        "NEG on paired": df["NEG_on_paired"], "NEG on unpaired": df["NEG_on_unpaired"],
        "added": [frac(n, k) for n, k in zip(df["added_NEG"], df["added_NEG_correct"])],
        "removed": ["--" if pd.isna(n) else f"{int(n)} ({int(k)} were correct)"
                    for n, k in zip(df["removed_NEG"], df["removed_NEG_were_correct"])],
    })
    save_table(tex, out / "neg_by_lambda", csv_df=df, formats={"added": str, "removed": str},
               col_align="lrrrrrrll",
               header_groups=[("", 1), ("Predicted label totals", 4), ("NEG predictions", 2),
                              ("NEG vs. lambda = 0, same seed", 2)],
               col_names=[r"$\lambda$", *SHORT, "on paired (wrong)", "on unpaired (correct)", "added", "removed"],
               escape_headers=False)


# ---------------------------------------------------------------- 4. Jaccard quartiles
def jaccard_bins(ref) -> pd.Series:
    """Value-quantile bins of dev Jaccard (Q1..Q4); ties make the bins unequal in size."""
    edges = ref["jaccard"].quantile([0, 0.25, 0.5, 0.75, 1.0]).to_numpy()
    labels = [f"Q{i + 1} [{edges[i]:.2f}, {edges[i + 1]:.2f}]" for i in range(4)]
    return pd.cut(ref["jaccard"], edges, labels=labels, include_lowest=True)


def jaccard_quartile_accuracy(preds, ref) -> pd.DataFrame:
    bins = jaccard_bins(ref)
    gold = ref["gold"].to_numpy()
    rows = []
    for k, runs in preds.items():
        for b in bins.cat.categories:
            mask = (bins == b).to_numpy()
            accs = np.array([(p[mask] == gold[mask]).mean() for _, p in runs])
            rows.append({"method": k, "bin": b, "n_items": int(mask.sum()), "n_runs": len(runs),
                         "acc_mean": accs.mean(), "acc_std": accs.std(ddof=1) if len(accs) > 1 else np.nan})
    return pd.DataFrame(rows)


def write_jaccard(df, out: Path) -> None:
    wide = df.pivot(index="bin", columns="method", values=["acc_mean", "acc_std"])
    bins = list(dict.fromkeys(df["bin"]))
    tex = pd.DataFrame({"Jaccard bin": bins, "n": [int(df.loc[df["bin"] == b, "n_items"].iloc[0]) for b in bins]})
    for k in METHODS:
        tex[METHODS[k]["tex"]] = [
            f"{100 * wide.loc[b, ('acc_mean', k)]:.1f}" + ("" if np.isnan(wide.loc[b, ("acc_std", k)])
                                                          else f" $\\pm$ {100 * wide.loc[b, ('acc_std', k)]:.1f}")
            for b in bins]
    save_table(tex, out / "jaccard_quartile_accuracy", csv_df=df.round(4),
               formats={METHODS[k]["tex"]: str for k in METHODS},
               col_names=["Jaccard bin", "n"] + [METHODS[k]["tex"] for k in METHODS], escape_headers=False,
               col_align="lrcccc")

    sizes = list(tex["n"])
    plot_jaccard_quartile(df, bins, sizes, ["b1", "b2_std"], out / "fig_jaccard_quartile")
    plot_jaccard_quartile(df, bins, sizes, list(METHODS), out / "fig_jaccard_quartile_appendix")


def plot_jaccard_quartile(df, bins, sizes, methods: list[str], stem: Path) -> None:
    """Accuracy per Jaccard bin, one line per method (mean +/- 1 SD over seeds; B1 is one run)."""
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    x = np.arange(len(bins))
    for i, k in enumerate(methods):
        sub = df[df["method"] == k].set_index("bin").loc[bins]
        ax.errorbar(x + (i - (len(methods) - 1) / 2) * 0.08, 100 * sub["acc_mean"],
                    yerr=100 * sub["acc_std"].fillna(0), color=METHOD_COLORS[k], marker=METHOD_MARKERS[k],
                    markersize=6, linewidth=1.5, capsize=2.5, label=METHODS[k]["name"])
    ax.set_xticks(x, [f"{b}\nn={n}" for b, n in zip(bins, sizes)])
    ax.set_xlabel("token-set Jaccard(text1, text2), quartile bins on dev")
    ax.set_ylabel("accuracy (%)")
    ax.legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, 1.18))
    save_fig(fig, stem)


# ---------------------------------------------------------------- 5. lambda trade-off
def plot_lambda_tradeoff(results_dir: Path, out: Path) -> None:
    s = pd.read_csv(results_dir / "lambda_sweep_summary.csv")
    lam_star = json.loads((results_dir / "lambda_selection.json").read_text())["selected_lambda"]
    lams = sorted(s["lambda"].unique())
    x = np.arange(len(lams))
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4))
    style = {"std": ("b2_std", "standard inference"), "sym": ("b2_sym", "symmetric averaging (+ sym)")}
    for ax, (k, name) in zip(axes, [("weighted_f1", "weighted F1"), ("soft_cons", "SoftCons"), ("hard_cons", "HardCons")]):
        ax.axvspan(lams.index(lam_star) - 0.3, lams.index(lam_star) + 0.3, color="#efefef", zorder=0)
        for j, mode in enumerate(["std", "sym"]):
            sub = s[s["mode"] == mode].set_index("lambda").loc[lams]
            mk, label = style[mode]
            ax.errorbar(x + (j - 0.5) * 0.12, 100 * sub[f"dev_{k}_mean"], yerr=100 * sub[f"dev_{k}_std"],
                        color=METHOD_COLORS[mk], marker=METHOD_MARKERS[mk], markersize=6, linewidth=1.5,
                        capsize=2.5, label=label)
        ax.set_xticks(x, [f"{v:g}" for v in lams])
        ax.set_xlabel("λ (JS consistency weight)")
        ax.set_title(f"dev {name}")
    axes[0].set_ylabel("score (%), mean ± 1 SD")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.06))
    fig.text(0.5, -0.04, f"shaded: λ = {lam_star:g}, selected on validation (fold 0) only", ha="center",
             fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save_fig(fig, out / "fig_lambda_tradeoff")


# ---------------------------------------------------------------- 6. error sample + tagging
def build_error_sample(ref, preds, n: int = 50, seed: int = 42) -> pd.DataFrame:
    """n random B2 std seed-13 dev errors (pandas sample, random_state=seed), with JS + sym seed-13 predictions."""
    b2 = dict(preds["b2_std"])[13]
    best = dict(preds["js_sym"])[13]
    err = ref[b2 != ref["gold"].to_numpy()].copy()
    err["pred_b2"] = [ID2LABEL[int(v)] for v in b2[err.index]]
    err["pred_best"] = [ID2LABEL[int(v)] for v in best[err.index]]
    sample = err.sample(n=n, random_state=seed)
    return pd.DataFrame({"instance_id": sample["instance_id"], "text1": sample["text1"], "text2": sample["text2"],
                         "gold": sample["label"], "pred_b2": sample["pred_b2"], "pred_best": sample["pred_best"],
                         "category_a": "", "category_b": ""}).reset_index(drop=True)


def write_error_categories(out: Path) -> None:
    lines = ["# Error categories for error_sample.csv", "",
             "Tag each row with exactly one category per annotator (`category_a`, `category_b`), "
             "using the names below verbatim. Tag independently, then run `python -m src.analyze`.", ""]
    lines += [f"- `{name}`: {desc}" for name, desc in ERROR_CATEGORIES.items()]
    (out / "error_categories.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_error_sample(ref, preds, out: Path, force: bool = False) -> pd.DataFrame:
    """Create error_sample.csv once; never overwrite an existing (possibly tagged) file unless `force`."""
    path = out / "error_sample.csv"
    fresh = build_error_sample(ref, preds)
    if path.exists() and not force:
        existing = pd.read_csv(path, keep_default_na=False)
        if list(existing["instance_id"]) != list(fresh["instance_id"]):
            warnings.warn(f"{path} differs from the deterministic sample; keeping the existing file")
        return existing
    fresh.to_csv(path, index=False)
    return fresh


def tagging_summary(sample: pd.DataFrame) -> dict | None:
    """Kappa and per-category counts once both annotators tagged every row; None if not finished."""
    a = sample["category_a"].astype(str).str.strip()
    b = sample["category_b"].astype(str).str.strip()
    if not ((a != "").all() and (b != "").all()):
        return None
    bad = sorted((set(a) | set(b)) - set(ERROR_CATEGORIES))
    if bad:
        raise ValueError(f"unknown categories in error_sample.csv: {bad}; allowed: {list(ERROR_CATEGORIES)}")
    fixed = (sample["pred_best"] == sample["gold"]).to_numpy()
    rows = []
    for cat in ERROR_CATEGORIES:
        ia, ib = (a == cat).to_numpy(), (b == cat).to_numpy()
        rows.append({"category": cat, "n_a": int(ia.sum()), "n_b": int(ib.sum()), "n_agreed": int((ia & ib).sum()),
                     "fixed_by_best_a": int((ia & fixed).sum()), "fixed_by_best_b": int((ib & fixed).sum())})
    return {"kappa": float(cohen_kappa_score(a, b)), "agreement": float((a == b).mean()),
            "n": len(sample), "fixed_by_best": int(fixed.sum()), "per_category": pd.DataFrame(rows)}


def write_error_analysis(ref, preds, out: Path, force: bool = False) -> dict | None:
    write_error_categories(out)
    sample = ensure_error_sample(ref, preds, out, force)
    summ = tagging_summary(sample)
    fixed = int((sample["pred_best"] == sample["gold"]).sum())
    status = {"n_sample": len(sample), "fixed_by_best": fixed, "tagged": summ is not None}
    if summ is not None:
        pc = summ["per_category"]
        pc.to_csv(out / "error_tagging_per_category.csv", index=False)
        save_table(pc, out / "error_tagging_per_category", col_align="lrrrrr",
                   col_names=["Category", "A", "B", "both", "fixed (A)", "fixed (B)"])
        status.update({k: summ[k] for k in ("kappa", "agreement")})
    (out / "error_tagging_summary.json").write_text(json.dumps(status, indent=2) + "\n")
    return status


# ---------------------------------------------------------------- 7. paired bootstrap
def resample_weights(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n) multiplicities of a with-replacement resample of n units."""
    idx = rng.integers(0, n, size=(n_boot, n))
    flat = (np.arange(n_boot)[:, None] * n + idx).ravel()
    return np.bincount(flat, minlength=n_boot * n).reshape(n_boot, n).astype(np.float64)


def weighted_f1_from_confusions(conf: np.ndarray) -> np.ndarray:
    """Official weighted F1 for a batch of confusion matrices, shape (B, 4, 4) rows = gold."""
    tp = np.diagonal(conf, axis1=1, axis2=2)
    support, predicted = conf.sum(2), conf.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(predicted > 0, tp / predicted, 0.0)
        rec = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return (support / support.sum(1, keepdims=True) * f1).sum(1)


def resampled_metrics(pred, gold, pairs, w_item, w_pair) -> dict[str, np.ndarray]:
    """Weighted F1 (items resampled) and SoftCons/HardCons (pairs resampled) for every bootstrap replicate."""
    onehot = np.zeros((len(gold), 16))
    onehot[np.arange(len(gold)), gold * 4 + pred] = 1.0
    f1 = weighted_f1_from_confusions((w_item @ onehot).reshape(-1, 4, 4))
    po, pf = pred[pairs[:, 0]], pred[pairs[:, 1]]
    soft = ((po != NEG) & (np.array(PERM_IDX)[po] == pf)).astype(float)
    hard = ((po == gold[pairs[:, 0]]) & (pf == gold[pairs[:, 1]])).astype(float)
    n_p = len(pairs)
    return {"weighted_f1": f1, "soft_cons": w_pair @ soft / n_p, "hard_cons": w_pair @ hard / n_p}


def paired_bootstrap(preds, ref, pairs, n_boot: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Per seed and contrast (A - B): observed difference and 95% percentile CI. Same resamples for all."""
    rng = np.random.default_rng(seed)
    w_item = resample_weights(len(ref), n_boot, rng)
    w_pair = resample_weights(len(pairs), n_boot, rng)
    ones_i, ones_p = np.ones((1, len(ref))), np.ones((1, len(pairs)))
    gold = ref["gold"].to_numpy()
    rows = []
    for a, b in CONTRASTS:
        pa, pb = dict(preds[a]), dict(preds[b])
        for s in SEEDS:
            ra = resampled_metrics(pa[s], gold, pairs, w_item, w_pair)
            rb = resampled_metrics(pb[s], gold, pairs, w_item, w_pair)
            oa = resampled_metrics(pa[s], gold, pairs, ones_i, ones_p)
            ob = resampled_metrics(pb[s], gold, pairs, ones_i, ones_p)
            for k in BOOT_METRICS:
                d = ra[k] - rb[k]
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"contrast": f"{a} - {b}", "a": a, "b": b, "seed": s, "metric": k,
                             "a_obs": float(oa[k][0]), "b_obs": float(ob[k][0]), "diff_obs": float(oa[k][0] - ob[k][0]),
                             "ci_low": float(lo), "ci_high": float(hi), "frac_diff_le_0": float((d <= 0).mean()),
                             "ci_excludes_0": bool(lo > 0 or hi < 0), "n_boot": n_boot})
    return pd.DataFrame(rows)


def write_bootstrap(df, out: Path) -> None:
    df.round(6).to_csv(out / "bootstrap_ci.csv", index=False)
    names = {"weighted_f1": "F1", "soft_cons": "SoftCons", "hard_cons": "HardCons"}
    rows = []
    for (a, b, s), g in df.groupby(["a", "b", "seed"], sort=False):
        row = {"Contrast": f"{METHODS[a]['tex']} vs {METHODS[b]['tex']}", "Seed": int(s)}
        for k in BOOT_METRICS:
            r = g[g["metric"] == k].iloc[0]
            row[names[k]] = f"{100 * r.diff_obs:+.2f} [{100 * r.ci_low:+.2f}, {100 * r.ci_high:+.2f}]"
        rows.append(row)
    tex = pd.DataFrame(rows)
    save_table(tex, out / "bootstrap_ci", csv_df=df.round(6),
               formats={c: str for c in ["Contrast", "F1", "SoftCons", "HardCons"]}, col_align="lrccc",
               col_names=["Contrast (A vs B)", "Seed", r"$\Delta$ F1 [95\% CI]", r"$\Delta$ SoftCons [95\% CI]",
                          r"$\Delta$ HardCons [95\% CI]"], escape_headers=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.0), sharey=True)
    # each contrast gets a header row (group label) followed by one row per seed
    group_y = {c: ci * (len(SEEDS) + 1.6) for ci, c in enumerate(CONTRASTS)}
    ys = {(c, s): group_y[c] + 1 + j for c in CONTRASTS for j, s in enumerate(SEEDS)}
    for ax, k in zip(axes, BOOT_METRICS):
        ax.axvline(0, color=TEXT_SECONDARY, linewidth=0.8)
        for a, b in CONTRASTS:
            for s in SEEDS:
                r = df[(df["a"] == a) & (df["b"] == b) & (df["seed"] == s) & (df["metric"] == k)].iloc[0]
                ax.errorbar(100 * r.diff_obs, ys[((a, b), s)],
                            xerr=[[100 * (r.diff_obs - r.ci_low)], [100 * (r.ci_high - r.diff_obs)]],
                            fmt=METHOD_MARKERS[a], color=METHOD_COLORS[a], markersize=6, capsize=2.5, linewidth=1.5,
                            label=f"{METHODS[a]['name']} − {METHODS[b]['name']}" if s == SEEDS[0] else None)
        ax.set_title(f"Δ {names[k]} (points)")
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.6)
        ax.grid(axis="y", visible=False)
    ticks = sorted([(y, f"seed {s}", False) for (_, s), y in ys.items()]
                   + [(y, f"{METHODS[a]['name']} − {METHODS[b]['name']}", True) for (a, b), y in group_y.items()])
    axes[0].set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    for lbl, (_, _, is_group) in zip(axes[0].get_yticklabels(), ticks):
        if is_group:
            lbl.set_fontweight("bold")
    axes[0].tick_params(axis="y", length=0)
    axes[0].invert_yaxis()
    fig.text(0.5, -0.03, f"paired bootstrap on dev ({int(df['n_boot'].iloc[0]):,} resamples), 95% percentile CI; F1 resamples items, "
             "SoftCons/HardCons resample reversible pairs", ha="center", fontsize=8, color=TEXT_SECONDARY)
    fig.tight_layout()
    save_fig(fig, out / "fig_bootstrap_ci")


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="results/analysis")
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--force_resample", action="store_true", help="rebuild error_sample.csv (drops any tags!)")
    args = ap.parse_args()

    runs_dir, results_dir, out = Path(args.runs_dir), Path(args.results_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()
    check_lambda(results_dir)

    ref = load_reference()
    pairs = oriented_pairs(ref)
    preds = load_predictions(runs_dir, ref)
    # sanity: every loaded run reproduces its own official scores
    for k, runs in preds.items():
        for (s, p), run in zip(runs, METHODS[k]["runs"]):
            off = json.loads((runs_dir / run / f"official_scores_{METHODS[k]['col'][5:]}" / "scores.json").read_text())
            loc = dico_metrics(ref, dict(zip(ref["instance_id"], (ID2LABEL[int(v)] for v in p))))
            assert all(abs(loc[m] - off[m]) < 1e-9 for m in BOOT_METRICS), f"{run}: predictions != official scores"

    conf = confusions(preds, ref)
    write_confusions(conf, preds, out)
    long, summ = pair_breakdown(preds, pairs)
    write_pair_breakdown(long, summ, out)
    write_neg_structure(neg_structure(preds, ref), out)
    write_neg_by_lambda(neg_by_lambda(load_std_by_lambda(runs_dir, ref), ref), out)
    write_jaccard(jaccard_quartile_accuracy(preds, ref), out)
    plot_lambda_tradeoff(results_dir, out)
    status = write_error_analysis(ref, preds, out, args.force_resample)
    write_bootstrap(paired_bootstrap(preds, ref, pairs, n_boot=args.n_boot), out)

    print(f"wrote {len(list(out.iterdir()))} files to {out}/")
    print(f"error_sample.csv: {status['n_sample']} B2-std errors, JS + sym fixes {status['fixed_by_best']}; "
          + (f"kappa = {status['kappa']:.3f}" if status["tagged"] else "not tagged yet (fill category_a/category_b)"))


if __name__ == "__main__":
    main()
