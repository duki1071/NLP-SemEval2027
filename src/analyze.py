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
    tags are LLM-tagged (category_b) and author-reviewed (category_a = final tag): per-category counts of the
    final tag, how many JS + sym fixes, and which rows the review changed (no kappa: not independent annotations).
    Allowed categories = ERROR_CATEGORIES, which must match the author-maintained error_categories.md
 7. paired bootstrap (items for F1, reversible pairs for SoftCons/HardCons), per seed:
    B2 + sym vs B2 std, and JS + sym vs B2 + sym; 95% percentile CIs
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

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
# Order = tie-break order of the author-maintained results/analysis/error_categories.md (checked at run time,
# never written by code). Descriptions are copied verbatim from that file.
ERROR_CATEGORIES = {
    "suspected annotation noise": "the gold label itself looks wrong or arbitrary.",
    "quantities/numbers": "the error involves numbers, quantifiers, units or currency.",
    "world knowledge": "the label needs facts not stated in the text, including taxonomic and part-whole relations "
                       '(e.g. "Pakistan jailbreak" / "Taliban prison break", "a chocolate bar" / "a candy bar", '
                       '"runway" / "airport").',
    "function-word/preposition convention": "the difference is in prepositions, articles or other function words, and "
                                            'the label follows an annotation convention (e.g. "in hospital" / "inside a hospital facility").',
    "modifier/specificity": "one side adds or drops a content modifier that makes it more specific, and the error "
                            'misses that direction (e.g. "game" / "a video game").',
    "lexical paraphrase": 'the label hinges on recognizing synonyms or rewordings (e.g. "image" / "photo").',
    "morphology/tense": 'the difference is inflection, tense, aspect or number (e.g. "are playing" / "plays").',
    "NEG/entailment boundary": "gold and prediction disagree on whether any entailment holds, the phrases are related "
                               "but too loosely or too strongly to count, and no category above explains the error.",
    "other": 'none of the above (say why in a note, e.g. modality "may be trapped" / "trapped").',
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


def neg_by_lambda_per_seed(by_lam: dict, ref: pd.DataFrame) -> pd.DataFrame:
    """One row per (lambda > 0, seed): change in NEG predictions and in NEG on paired items vs lambda = 0, same seed."""
    paired = ref["paired"].to_numpy()
    rows = []
    for lam in LAMBDAS[1:]:
        for s in SEEDS:
            p, p0 = by_lam[lam][s], by_lam[0.0][s]
            neg, neg0 = int((p == NEG).sum()), int((p0 == NEG).sum())
            par, par0 = int((paired & (p == NEG)).sum()), int((paired & (p0 == NEG)).sum())
            rows.append({"lambda": f"{lam:g}", "seed": s, "pred_NEG_lambda0": neg0, "pred_NEG": neg,
                         "net_change_NEG": neg - neg0, "NEG_on_paired_lambda0": par0, "NEG_on_paired": par,
                         "change_NEG_on_paired": par - par0})
    return pd.DataFrame(rows)


def write_neg_by_lambda_per_seed(df: pd.DataFrame, out: Path) -> None:
    """Wide table: lambda x seed changes, with the number of positive (lambda, seed) cells."""
    tex_rows = []
    for lam, g in df.groupby("lambda", sort=False):
        g = g.set_index("seed").loc[list(SEEDS)]
        tex_rows.append({"lambda": lam,
                         **{f"neg_s{s}": f"{g.loc[s, 'net_change_NEG']:+d}" for s in SEEDS},
                         "neg_pos": f"{int((g['net_change_NEG'] > 0).sum())}/{len(SEEDS)}",
                         **{f"par_s{s}": f"{g.loc[s, 'change_NEG_on_paired']:+d}" for s in SEEDS},
                         "par_pos": f"{int((g['change_NEG_on_paired'] > 0).sum())}/{len(SEEDS)}"})
    tex_rows.append({"lambda": "all", **{f"neg_s{s}": "" for s in SEEDS},
                     "neg_pos": f"{int((df['net_change_NEG'] > 0).sum())}/{len(df)}",
                     **{f"par_s{s}": "" for s in SEEDS},
                     "par_pos": f"{int((df['change_NEG_on_paired'] > 0).sum())}/{len(df)}"})
    tex = pd.DataFrame(tex_rows)
    save_table(tex, out / "neg_by_lambda_per_seed", csv_df=df, formats={c: str for c in tex.columns[1:]},
               col_align="lrrrcrrrc",
               header_groups=[("", 1), ("net change in NEG predictions", 4), ("change in NEG on paired items", 4)],
               col_names=[r"$\lambda$", *[f"s{s}" for s in SEEDS], "$>0$", *[f"s{s}" for s in SEEDS], "$>0$"],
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


def categories_in_md(path: Path) -> list[str]:
    """Category names, in order, from the hand-written guideline (lines starting with - `name`:)."""
    return re.findall(r"^- `([^`]+)`:", path.read_text(encoding="utf-8"), flags=re.MULTILINE)


def check_error_categories(out: Path) -> None:
    """error_categories.md is author-maintained (never written by code); it must list ERROR_CATEGORIES in order."""
    path = out / "error_categories.md"
    if path.exists() and categories_in_md(path) != list(ERROR_CATEGORIES):
        raise ValueError(f"{path} lists {categories_in_md(path)}, but src/analyze.py has {list(ERROR_CATEGORIES)}")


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


TAGGING_PROTOCOL = "LLM-tagged, author-reviewed"
TAGGING_NOTE = ("category_b = initial tag by an LLM (Claude); category_a = the author's review of it, used as the "
                "final tag. The two columns are not independent annotations, so no inter-annotator agreement "
                "(kappa) is reported.")


def tagging_summary(sample: pd.DataFrame) -> dict | None:
    """Per-category counts of the final tag (category_a) and review changes; None until every row is tagged.

    Raises ValueError if any tag is not in ERROR_CATEGORIES.
    """
    final = sample["category_a"].astype(str).str.strip()
    llm = sample["category_b"].astype(str).str.strip()
    if not ((final != "").all() and (llm != "").all()):
        return None
    for col, tags in (("category_a", final), ("category_b", llm)):
        bad = sorted(set(tags) - set(ERROR_CATEGORIES))
        if bad:
            raise ValueError(f"unknown {col} tags in error_sample.csv: {bad}; allowed: {list(ERROR_CATEGORIES)}")
    fixed = (sample["pred_best"] == sample["gold"]).to_numpy()
    rows = []
    for cat in ERROR_CATEGORIES:
        is_cat = (final == cat).to_numpy()
        rows.append({"category": cat, "n": int(is_cat.sum()), "pct": 100 * is_cat.mean(),
                     "fixed_by_best": int((is_cat & fixed).sum()), "n_llm_initial": int((llm == cat).sum())})
    changed = sample.loc[(final != llm).to_numpy(),
                         ["instance_id", "text1", "text2", "gold", "pred_b2", "category_b", "category_a"]] \
        .rename(columns={"category_b": "llm_tag", "category_a": "final_tag"}).reset_index(drop=True)
    return {"n": len(sample), "fixed_by_best": int(fixed.sum()), "n_changed_in_review": len(changed),
            "changed": changed, "per_category": pd.DataFrame(rows)}


def write_error_analysis(ref, preds, out: Path, force: bool = False) -> dict | None:
    check_error_categories(out)
    sample = ensure_error_sample(ref, preds, out, force)
    summ = tagging_summary(sample)
    fixed = int((sample["pred_best"] == sample["gold"]).sum())
    status = {"n_sample": len(sample), "fixed_by_best": fixed, "tagged": summ is not None}
    if summ is not None:
        pc = summ["per_category"]
        total = {"category": "total", "n": int(pc["n"].sum()), "pct": 100.0,
                 "fixed_by_best": int(pc["fixed_by_best"].sum()), "n_llm_initial": int(pc["n_llm_initial"].sum())}
        pc = pd.concat([pc, pd.DataFrame([total])], ignore_index=True)
        save_table(pc, out / "error_tagging_per_category", csv_df=pc.assign(tagging=TAGGING_PROTOCOL).round(2),
                   formats={"pct": "{:.0f}"}, col_align="lrrrr",
                   col_names=[f"Category ({TAGGING_PROTOCOL})", "n", "\\%", "fixed by JS + sym", "LLM tag before review"],
                   escape_headers=False)
        summ["changed"].to_csv(out / "error_review_changes.csv", index=False)
        status.update({"tagging": TAGGING_PROTOCOL, "note": TAGGING_NOTE,
                       "n_changed_in_review": summ["n_changed_in_review"],
                       "changed_instance_ids": list(summ["changed"]["instance_id"])})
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


# ================================================================ R6b
# Uses existing run outputs only. Methods: B2 std, B2 + sym, JS (lambda=1) + sym; seeds 13, 42, 2027.
R6B_METHODS = ("b2_std", "b2_sym", "js_sym")
ERROR_TYPES = ("NEG on paired", "non-NEG on unpaired", "wrong non-NEG on paired")


def load_probs(runs_dir: Path, ref: pd.DataFrame, key: str) -> list[tuple[int, np.ndarray]]:
    """[(seed, probabilities (n, 4) in LABELS order, ref row order)] for a method's inference mode."""
    mode = METHODS[key]["col"].removeprefix("pred_")
    cols = [f"p_{mode}_{l}" for l in LABELS]
    out = []
    for run in METHODS[key]["runs"]:
        df = pd.read_csv(runs_dir / run / "dev_probs_full.csv").set_index("instance_id")
        out.append((int(run.rsplit("_s", 1)[1]), df.loc[ref["instance_id"], cols].to_numpy()))
    return out


def item_features(ref: pd.DataFrame) -> pd.DataFrame:
    """Lexical features of every dev item (same definitions as src/data_audit.py)."""
    return pd.DataFrame([lexical_features(a, b) for a, b in zip(ref["text1"], ref["text2"])])


def twin_index(ref: pd.DataFrame, pairs: np.ndarray) -> np.ndarray:
    """Row index of each item's reverse twin, -1 for unpaired items."""
    twin = np.full(len(ref), -1)
    twin[pairs[:, 0]], twin[pairs[:, 1]] = pairs[:, 1], pairs[:, 0]
    return twin


def error_type(gold: int, pred: int) -> str | None:
    """None if correct; else one of ERROR_TYPES (on dev, gold NEG <=> unpaired)."""
    if pred == gold:
        return None
    if gold == NEG:
        return "non-NEG on unpaired"
    return "NEG on paired" if pred == NEG else "wrong non-NEG on paired"


# ---------------------------------------------------------------- R6b-1 oracle NEG decision
def oracle_predictions(probs: np.ndarray, gold: np.ndarray) -> np.ndarray:
    """ORACLE, not a system: gold NEG items -> NEG; other items -> argmax over EQ/FWD/BWD."""
    return np.where(gold == NEG, NEG, probs[:, :NEG].argmax(1))


def oracle_neg(runs_dir: Path, ref: pd.DataFrame, preds) -> pd.DataFrame:
    """Per method: actual (stored predictions) vs oracle-NEG-decision metrics (mean +/- sample std over seeds)."""
    gold = ref["gold"].to_numpy()
    rows = []
    for key in R6B_METHODS:
        per_seed = {"actual": [], "oracle": []}
        actual = dict(preds[key])
        for s, p in load_probs(runs_dir, ref, key):
            for variant, pred in (("actual", actual[s]), ("oracle", oracle_predictions(p, gold))):
                per_seed[variant].append(dico_metrics(ref, dict(zip(ref["instance_id"], (ID2LABEL[int(v)] for v in pred)))))
        row = {"analysis": "ORACLE (gold NEG decision used), not a system", "method": key,
               "n_seeds": len(per_seed["actual"])}
        for variant, ms in per_seed.items():
            for k in BOOT_METRICS:
                vals = np.array([m[k] for m in ms])
                row[f"{variant}_{k}_mean"], row[f"{variant}_{k}_std"] = vals.mean(), vals.std(ddof=1)
        for k in BOOT_METRICS:
            row[f"gain_{k}"] = row[f"oracle_{k}_mean"] - row[f"actual_{k}_mean"]
        rows.append(row)
    return pd.DataFrame(rows)


def direction_confusion(preds, ref) -> pd.DataFrame:
    """Paired items only, actual predictions: 3x3 gold x predicted over EQ/FWD/BWD for non-NEG predictions
    (summed over seeds), plus how many paired items of each gold label were predicted NEG (excluded)."""
    gold, paired = ref["gold"].to_numpy(), ref["paired"].to_numpy()
    rows = []
    for key in R6B_METHODS:
        m = np.zeros((3, 3), dtype=int)
        excl = np.zeros(3, dtype=int)
        for _, p in preds[key]:
            for g in range(3):
                sel = paired & (gold == g)
                excl[g] += int((p[sel] == NEG).sum())
                m[g] += np.bincount(p[sel & (p != NEG)], minlength=4)[:3]
        for g in range(3):
            rows.append({"method": key, "gold": SHORT[g], **{f"pred_{SHORT[j]}": int(m[g, j]) for j in range(3)},
                         "excluded_pred_NEG": int(excl[g]), "direction_acc": m[g, g] / m[g].sum()})
    return pd.DataFrame(rows)


def write_oracle(orc: pd.DataFrame, dconf: pd.DataFrame, out: Path) -> None:
    tex = pd.DataFrame({"Method": [METHODS[k]["tex"] for k in orc["method"]]})
    for k, name in zip(BOOT_METRICS, ["F1", "SoftCons", "HardCons"]):
        tex[f"{name} actual"] = [f"{100 * m:.2f} $\\pm$ {100 * s:.2f}" for m, s in
                                 zip(orc[f"actual_{k}_mean"], orc[f"actual_{k}_std"])]
        tex[f"{name} oracle"] = [f"{100 * m:.2f} $\\pm$ {100 * s:.2f}" for m, s in
                                 zip(orc[f"oracle_{k}_mean"], orc[f"oracle_{k}_std"])]
    save_table(tex, out / "oracle_neg", csv_df=orc.round(6), formats={c: str for c in tex.columns},
               col_align="lcccccc",
               header_groups=[("", 1), ("Weighted F1", 2), ("SoftCons", 2), ("HardCons", 2)],
               col_names=["ORACLE analysis, not a system", "actual", "oracle NEG", "actual", "oracle NEG",
                          "actual", "oracle NEG"])
    tex = dconf.copy()
    tex.insert(0, "Method", [METHODS[k]["tex"] for k in tex.pop("method")])
    save_table(tex, out / "direction_confusion", csv_df=dconf.round(4),
               formats={"Method": str, "direction_acc": lambda v: f"{100 * v:.1f}"}, col_align="llrrrrr",
               header_groups=[("", 2), ("predicted (non-NEG only)", 3), ("", 2)],
               col_names=["Method", "gold", "EQ", "FWD", "BWD", "pred NEG (excluded)", "acc. (\\%)"],
               escape_headers=False)


# ---------------------------------------------------------------- R6b-2 symmetric-inference flips (B2)
def flip_outcome(gold: int, std: int, sym: int) -> str:
    """For an item whose sym prediction differs from its std prediction."""
    if sym == gold:
        return "wrong->right"
    return "right->wrong" if std == gold else "wrong->wrong"


def sym_flips(preds, ref: pd.DataFrame, pairs: np.ndarray) -> pd.DataFrame:
    """One row per (item, seed) where B2's sym prediction != its std prediction (stored run predictions)."""
    gold, twin = ref["gold"].to_numpy(), twin_index(ref, pairs)
    std, sym = dict(preds["b2_std"]), dict(preds["b2_sym"])
    rows = []
    for s in SEEDS:
        for i in np.flatnonzero(std[s] != sym[s]):
            t = twin[i]
            twin_cat = "unpaired (no twin)" if t < 0 else ("twin std = NEG" if std[s][t] == NEG else "twin std != NEG")
            rows.append({"seed": s, "instance_id": ref["instance_id"].iloc[i], "gold": SHORT[gold[i]],
                         "std": SHORT[std[s][i]], "sym": SHORT[sym[s][i]], "twin": twin_cat,
                         "outcome": flip_outcome(gold[i], std[s][i], sym[s][i])})
    return pd.DataFrame(rows)


def _outcome_table(flips: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Flip outcome counts grouped by `by`, largest groups first, with a total row at the end."""
    outcomes = ["wrong->right", "right->wrong", "wrong->wrong"]
    t = flips.groupby(by + ["outcome"]).size().unstack(fill_value=0).reindex(columns=outcomes, fill_value=0)
    t.insert(0, "flips", t.sum(axis=1))
    t["net_gain"] = t["wrong->right"] - t["right->wrong"]
    t = t.reset_index().sort_values(["flips", *by], ascending=[False] + [True] * len(by))
    total = {c: "total" for c in by} | {c: int(t[c].sum()) for c in ["flips", *outcomes, "net_gain"]}
    return pd.concat([t, pd.DataFrame([total])], ignore_index=True)


def write_sym_flips(flips: pd.DataFrame, out: Path) -> None:
    flips.to_csv(out / "sym_flips_items.csv", index=False)
    by_pair = _outcome_table(flips, ["std", "sym"])
    save_table(by_pair, out / "sym_flips_by_pred", col_align="llrrrrr",
               col_names=["std pred", "sym pred", "flips", r"wrong$\to$right", r"right$\to$wrong", r"wrong$\to$wrong", "net"],
               escape_headers=False)
    by_twin = _outcome_table(flips, ["twin"])
    save_table(by_twin, out / "sym_flips_by_twin", col_align="lrrrrr",
               col_names=["twin's std prediction", "flips", r"wrong$\to$right", r"right$\to$wrong", r"wrong$\to$wrong", "net"],
               escape_headers=False)


# ---------------------------------------------------------------- R6b-3 EQ -> NEG errors
def eq_neg_features(preds, ref, feats: pd.DataFrame) -> pd.DataFrame:
    """Gold-EQ (item, seed) occurrences predicted NEG vs predicted EQ: lexical feature summary per method."""
    is_eq = (ref["gold"] == LABEL2ID["EQUIVALENCE"]).to_numpy()
    rows = []
    for key in R6B_METHODS:
        for group, target in (("EQ -> NEG (error)", NEG), ("EQ -> EQ (correct)", LABEL2ID["EQUIVALENCE"])):
            occ = pd.concat([feats[is_eq & (p == target)] for _, p in preds[key]])
            j = occ["jaccard"]
            rows.append({"method": key, "group": group, "n_occurrences": len(occ),
                         "n_items": int(np.any([is_eq & (p == target) for _, p in preds[key]], axis=0).sum()),
                         "jaccard_mean": j.mean(), "jaccard_median": j.median(), "jaccard_q1": j.quantile(0.25),
                         "jaccard_q3": j.quantile(0.75), "pct_jaccard_0": 100 * (j == 0).mean(),
                         "pct_t2_in_t1": 100 * occ["t2_in_t1"].mean(), "pct_t1_in_t2": 100 * occ["t1_in_t2"].mean(),
                         "pct_same_set": 100 * occ["same_set"].mean(), "abs_len_diff_mean": occ["len_diff"].abs().mean(),
                         "shared_mean": occ["shared"].mean()})
    return pd.DataFrame(rows)


def eq_neg_examples(preds, ref, feats: pd.DataFrame, n: int = 15, seed: int = 42) -> pd.DataFrame:
    """n random gold-EQ items that B2 std predicts NEG in >= 1 seed (sample seed 42), with per-method seed counts."""
    is_eq = (ref["gold"] == LABEL2ID["EQUIVALENCE"]).to_numpy()
    counts = {k: sum((p == NEG).astype(int) for _, p in preds[k]) for k in R6B_METHODS}
    cand = np.flatnonzero(is_eq & (counts["b2_std"] >= 1))
    pick = pd.Series(cand).sample(n=min(n, len(cand)), random_state=seed).to_numpy()
    df = pd.DataFrame({
        "instance_id": ref["instance_id"].iloc[pick].to_numpy(), "text1": ref["text1"].iloc[pick].to_numpy(),
        "text2": ref["text2"].iloc[pick].to_numpy(), "jaccard": feats["jaccard"].iloc[pick].round(3).to_numpy(),
        "t2_in_t1": feats["t2_in_t1"].iloc[pick].to_numpy(), "t1_in_t2": feats["t1_in_t2"].iloc[pick].to_numpy(),
        **{f"seeds_pred_NEG_{k}": counts[k][pick] for k in R6B_METHODS}})
    return df.sort_values(["seeds_pred_NEG_b2_std", "instance_id"], ascending=[False, True]).reset_index(drop=True)


def write_eq_neg(feat_tab: pd.DataFrame, examples: pd.DataFrame, out: Path) -> None:
    tex = pd.DataFrame({
        "Method": [METHODS[k]["tex"] for k in feat_tab["method"]], "Group": feat_tab["group"],
        "n": feat_tab["n_occurrences"], "Jaccard median [IQR]": [f"{m:.2f} [{a:.2f}, {b:.2f}]" for m, a, b in
                                                                 zip(feat_tab["jaccard_median"], feat_tab["jaccard_q1"], feat_tab["jaccard_q3"])],
        "J=0": feat_tab["pct_jaccard_0"], "t2 in t1": feat_tab["pct_t2_in_t1"], "t1 in t2": feat_tab["pct_t1_in_t2"],
        "equal": feat_tab["pct_same_set"]})
    save_table(tex, out / "eq_neg_features", csv_df=feat_tab.round(4),
               formats={"Method": str, **{c: "{:.1f}" for c in ["J=0", "t2 in t1", "t1 in t2", "equal"]}},
               col_align="llrcrrrr",
               col_names=["Method", "Gold EQ predicted", "n (item x seed)", "Jaccard median [IQR]", "\\% J=0",
                          "\\% t2$\\subseteq$t1", "\\% t1$\\subseteq$t2", "\\% equal sets"], escape_headers=False)
    examples.to_csv(out / "eq_neg_examples.csv", index=False)


# ---------------------------------------------------------------- R6b-4 seed agreement (B2 std)
def item_error_type(gold: int, wrong_preds: list[int]) -> str:
    """Error type of an item across the seeds that get it wrong; 'mixed' if the seeds disagree on the type."""
    types = {error_type(gold, p) for p in wrong_preds}
    return types.pop() if len(types) == 1 else "mixed"


def seed_agreement(preds, ref) -> pd.DataFrame:
    """Per dev item: B2 std predictions per seed, number of seeds wrong (0-3), item error type."""
    gold = ref["gold"].to_numpy()
    runs = dict(preds["b2_std"])
    p = np.stack([runs[s] for s in SEEDS], axis=1)
    n_wrong = (p != gold[:, None]).sum(1)
    types = [item_error_type(g, [int(v) for v in row if v != g]) if k else "" for g, row, k in zip(gold, p, n_wrong)]
    other = {k: sum((pp != gold).astype(int) for _, pp in preds[k]) for k in ("b2_sym", "js_sym")}
    return pd.DataFrame({
        "instance_id": ref["instance_id"], "text1": ref["text1"], "text2": ref["text2"],
        "gold": [SHORT[g] for g in gold], "paired": ref["paired"],
        **{f"b2_std_s{s}": [SHORT[v] for v in p[:, i]] for i, s in enumerate(SEEDS)},
        "n_seeds_wrong": n_wrong, "error_type": types,
        "n_seeds_wrong_b2_sym": other["b2_sym"], "n_seeds_wrong_js_sym": other["js_sym"]})


def write_seed_agreement(sa: pd.DataFrame, feats: pd.DataFrame, out: Path) -> None:
    by_label = pd.crosstab(sa["gold"], sa["n_seeds_wrong"]).reindex(index=SHORT, columns=range(4), fill_value=0)
    by_label.columns = [f"wrong_in_{c}" for c in by_label.columns]
    by_label["items"] = by_label.sum(axis=1)
    by_label.loc["total"] = by_label.sum()
    by_label = by_label.reset_index().rename(columns={"index": "gold"})
    save_table(by_label, out / "seed_agreement_by_label", col_align="lrrrrr",
               header_groups=[("", 1), ("B2 std seeds wrong", 4), ("", 1)],
               col_names=["gold", "0", "1", "2", "3", "items"])
    wrong = sa[sa["n_seeds_wrong"] > 0]
    by_type = pd.crosstab(wrong["error_type"], wrong["n_seeds_wrong"]) \
        .reindex(index=[*ERROR_TYPES, "mixed"], columns=[1, 2, 3], fill_value=0)
    by_type.columns = [f"wrong_in_{c}" for c in by_type.columns]
    by_type["items"] = by_type.sum(axis=1)
    by_type.loc["total"] = by_type.sum()
    by_type = by_type.reset_index().rename(columns={"index": "error_type"})
    save_table(by_type, out / "seed_agreement_by_error_type", col_align="lrrrr",
               header_groups=[("", 1), ("B2 std seeds wrong", 3), ("", 1)],
               col_names=["item error type", "1", "2", "3", "items"])
    core = sa[sa["n_seeds_wrong"] == len(SEEDS)].copy()
    core.insert(5, "jaccard", feats.loc[core.index, "jaccard"].round(3))
    core["same_wrong_pred_all_seeds"] = core[[f"b2_std_s{s}" for s in SEEDS]].nunique(axis=1) == 1
    core.to_csv(out / "hard_core.csv", index=False)


def run_r6b(runs_dir: Path, ref: pd.DataFrame, pairs: np.ndarray, preds, out: Path) -> None:
    """All R6b items; no training, existing run outputs only."""
    feats = item_features(ref)
    write_oracle(oracle_neg(runs_dir, ref, preds), direction_confusion(preds, ref), out)
    write_sym_flips(sym_flips(preds, ref, pairs), out)
    write_eq_neg(eq_neg_features(preds, ref, feats), eq_neg_examples(preds, ref, feats), out)
    write_seed_agreement(seed_agreement(preds, ref), feats, out)


# ---------------------------------------------------------------- paper export
EXPORT_SOURCES = ("results", "results/data_stats", "results/analysis", "results/runs/b1_lexlr")


def export_paper(dest: Path, root: Path = Path(".")) -> pd.DataFrame:
    """Copy every LaTeX table (*.tex) to dest/tables/ and every PDF figure to dest/figs/; write a manifest.

    Sources: EXPORT_SOURCES (non-recursive). Raises if two sources share a file name.
    """
    import shutil
    rows = []
    for src_dir in EXPORT_SOURCES:
        for path in sorted((root / src_dir).glob("*")):
            kind = {".tex": "tables", ".pdf": "figs"}.get(path.suffix)
            if kind and path.is_file():
                rows.append({"file": f"{kind}/{path.name}", "source": str(Path(src_dir) / path.name)})
    manifest = pd.DataFrame(rows)
    dup = manifest[manifest["file"].duplicated(keep=False)]
    if not dup.empty:
        raise ValueError(f"export name collision: {dup.to_dict('records')}")
    for sub in ("tables", "figs"):
        if (dest / sub).exists():
            shutil.rmtree(dest / sub)  # exported copies only; regenerated from results/
        (dest / sub).mkdir(parents=True)
    for r in manifest.itertuples():
        shutil.copy2(root / r.source, dest / r.file)
    manifest.to_csv(dest / "export_manifest.csv", index=False)
    return manifest


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="results/analysis")
    ap.add_argument("--n_boot", type=int, default=10_000)
    ap.add_argument("--force_resample", action="store_true", help="rebuild error_sample.csv (drops any tags!)")
    ap.add_argument("--export", default=None, metavar="DIR",
                    help="after the analysis, copy all LaTeX tables to DIR/tables/ and PDF figures to DIR/figs/")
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
    by_lam = load_std_by_lambda(runs_dir, ref)
    write_neg_by_lambda(neg_by_lambda(by_lam, ref), out)
    write_neg_by_lambda_per_seed(neg_by_lambda_per_seed(by_lam, ref), out)
    write_jaccard(jaccard_quartile_accuracy(preds, ref), out)
    plot_lambda_tradeoff(results_dir, out)
    status = write_error_analysis(ref, preds, out, args.force_resample)
    write_bootstrap(paired_bootstrap(preds, ref, pairs, n_boot=args.n_boot), out)
    run_r6b(runs_dir, ref, pairs, preds, out)

    print(f"wrote {len(list(out.iterdir()))} files to {out}/")
    print(f"error_sample.csv: {status['n_sample']} B2-std errors, JS + sym fixes {status['fixed_by_best']}; "
          + (f"{TAGGING_PROTOCOL}; review changed {status['n_changed_in_review']} row(s)" if status["tagged"]
             else "not tagged yet (fill category_a/category_b)"))
    if args.export:
        manifest = export_paper(Path(args.export))
        n_tab = int(manifest["file"].str.startswith("tables/").sum())
        print(f"exported {n_tab} LaTeX tables and {len(manifest) - n_tab} PDF figures to {args.export} "
              f"(see {Path(args.export) / 'export_manifest.csv'})")


if __name__ == "__main__":
    main()
