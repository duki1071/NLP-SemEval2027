"""Data audit for DiCo-NLI Track 1 (English): numbers for the data section.

Run from the repo root:  python -m src.data_audit
Writes to results/data_stats/: CSV + LaTeX tables, PDF + PNG figures, samples.md, summary.md.
Item-level features are not saved; recompute them with `item_features(load_splits(...))`.

Splits: train (all folds), train folds 1-4, val fold 0 (from splits/track1_train_5fold.csv),
and dev (labels from the official dev reference.csv only).
An item is "paired" if its reverse_pair_id twin is present in the same split.

Tokenization (lengths and lexical features): lowercase, word tokens = regex \\w+
(punctuation dropped). Subset flags are on token SETS, so equal sets count as subsets.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import LABELS, sigma
from src.plot_style import LABEL_COLORS, LABEL_SHORT, TEXT_SECONDARY, apply_style, plt, save_fig
from src.tables import save_table

SPLIT_NAMES = {
    "train_all": "Train (all folds)",
    "train_f1-4": "Train (folds 1-4)",
    "val_f0": "Val (fold 0)",
    "dev": "Dev",
}
FIG_SPLITS = ["train_all", "dev"]  # splits shown in the per-label figures
TOKEN_RE = re.compile(r"\w+")


# ---------------------------------------------------------------- features
def tokenize(text: object) -> list[str]:
    """Lowercased word tokens (regex \\w+); punctuation is dropped."""
    return TOKEN_RE.findall(str(text).lower())


def lexical_features(text1: object, text2: object) -> dict:
    """Length and overlap features of one (text1, text2) item, on token sets for overlap."""
    t1, t2 = tokenize(text1), tokenize(text2)
    s1, s2 = set(t1), set(t2)
    union = s1 | s2
    shared = len(s1 & s2)
    return {
        "len1": len(t1),
        "len2": len(t2),
        "len_diff": len(t1) - len(t2),
        "shared": shared,
        "jaccard": shared / len(union) if union else 1.0,
        "t2_in_t1": s2 <= s1,
        "t1_in_t2": s1 <= s2,
        "same_set": s1 == s2,
    }


# ---------------------------------------------------------------- loading
def load_splits(split_csv: str, dev_ref: str) -> dict[str, pd.DataFrame]:
    """Return {split key: frame with instance_id, text1, text2, label, reverse_pair_id, paired}."""
    cols = ["instance_id", "text1", "text2", "label", "reverse_pair_id"]
    folds = pd.read_csv(split_csv)
    dev = pd.read_csv(dev_ref)  # dev gold labels come ONLY from reference.csv
    raw = {
        "train_all": folds,
        "train_f1-4": folds[folds["fold"] != 0],
        "val_f0": folds[folds["fold"] == 0],
        "dev": dev,
    }
    return {k: add_pair_info(v[cols].reset_index(drop=True)) for k, v in raw.items()}


def add_pair_info(df: pd.DataFrame) -> pd.DataFrame:
    """Add `has_rev_id` (reverse id given) and `paired` (twin present in this split)."""
    df = df.copy()
    rid = df["reverse_pair_id"].astype("string").str.strip()
    df["has_rev_id"] = rid.notna() & (rid != "")
    df["paired"] = df["has_rev_id"] & rid.isin(set(df["instance_id"].astype(str)))
    return df


# ---------------------------------------------------------------- tables
def label_counts(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per split: count and percent per label, plus total."""
    rows = []
    for key, df in splits.items():
        vc = df["label"].value_counts()
        row = {"split": key, "n": len(df)}
        for lab in LABELS:
            row[f"n_{LABEL_SHORT[lab]}"] = int(vc.get(lab, 0))
        for lab in LABELS:
            row[f"pct_{LABEL_SHORT[lab]}"] = round(100 * vc.get(lab, 0) / len(df), 2)
        rows.append(row)
    return pd.DataFrame(rows)


def paired_counts(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per split: paired / unpaired item counts per label."""
    rows = []
    for key, df in splits.items():
        row = {"split": key}
        for lab in LABELS:
            sub = df[df["label"] == lab]
            row[f"{LABEL_SHORT[lab]}_paired"] = int(sub["paired"].sum())
            row[f"{LABEL_SHORT[lab]}_unpaired"] = int((~sub["paired"]).sum())
        row["n_pairs"] = int(df["paired"].sum()) // 2
        row["n_unpaired"] = int((~df["paired"]).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def pairing_check(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Check `paired <=> label != NEGATIVE_OTHER` and gold sigma-consistency of every pair."""
    rows = []
    for key, df in splits.items():
        is_neg = df["label"] == "NEGATIVE_OTHER"
        gold = dict(zip(df["instance_id"].astype(str), df["label"]))
        pairs = {
            frozenset((str(i), str(r).strip()))
            for i, r, p in zip(df["instance_id"], df["reverse_pair_id"], df["paired"]) if p
        }
        sigma_viol = sum(gold[a] != sigma(gold[b]) for a, b in (tuple(p) for p in pairs))
        paired_neg = int((df["paired"] & is_neg).sum())
        unpaired_nonneg = int((~df["paired"] & ~is_neg).sum())
        rows.append({
            "split": key,
            "n": len(df),
            "n_paired_items": int(df["paired"].sum()),
            "n_pairs": len(pairs),
            "n_unpaired": int((~df["paired"]).sum()),
            "paired_and_NEG": paired_neg,
            "unpaired_and_nonNEG": unpaired_nonneg,
            "exceptions": paired_neg + unpaired_nonneg,
            "rev_id_twin_missing": int((df["has_rev_id"] & ~df["paired"]).sum()),
            "gold_sigma_violations": int(sigma_viol),
            "paired_iff_nonNEG": paired_neg + unpaired_nonneg == 0,
        })
    return pd.DataFrame(rows)


def item_features(splits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Item-level lexical features for every split (no text columns)."""
    parts = []
    for key, df in splits.items():
        feats = pd.DataFrame([lexical_features(a, b) for a, b in zip(df["text1"], df["text2"])])
        parts.append(pd.concat([df[["instance_id", "label", "paired"]].assign(split=key), feats], axis=1))
    out = pd.concat(parts, ignore_index=True)
    return out[["split", "instance_id", "label", "paired"] + [c for c in feats.columns]]


def lexical_by_label(items: pd.DataFrame) -> pd.DataFrame:
    """Per split x label: token lengths and lexical overlap summary."""
    rows = []
    for key in SPLIT_NAMES:
        for lab in LABELS:
            sub = items[(items["split"] == key) & (items["label"] == lab)]
            rows.append({
                "split": key,
                "label": LABEL_SHORT[lab],
                "n": len(sub),
                "len1_mean": sub["len1"].mean(),
                "len1_sd": sub["len1"].std(),
                "len1_median": sub["len1"].median(),
                "len2_mean": sub["len2"].mean(),
                "len2_sd": sub["len2"].std(),
                "len2_median": sub["len2"].median(),
                "len_diff_mean": sub["len_diff"].mean(),
                "len_diff_sd": sub["len_diff"].std(),
                "len_diff_median": sub["len_diff"].median(),
                "jaccard_mean": sub["jaccard"].mean(),
                "jaccard_median": sub["jaccard"].median(),
                "pct_t2_in_t1": 100 * sub["t2_in_t1"].mean(),
                "pct_t1_in_t2": 100 * sub["t1_in_t2"].mean(),
                "pct_same_set": 100 * sub["same_set"].mean(),
            })
    return pd.DataFrame(rows).round(4)


def write_tables(lc, pc, chk, lex, out: Path) -> None:
    """CSV + booktabs LaTeX for every table."""
    names = [LABEL_SHORT[l] for l in LABELS]

    tex = pd.DataFrame({"Split": lc["split"].map(SPLIT_NAMES)})
    for s in names:
        tex[s] = [f"{n} ({p:.1f}\\%)" for n, p in zip(lc[f"n_{s}"], lc[f"pct_{s}"])]
    tex["Total"] = lc["n"]
    save_table(tex, out / "label_counts", csv_df=lc, formats={s: str for s in names}, col_align="lrrrrr")

    tex = pc.copy()
    tex.insert(0, "Split", tex.pop("split").map(SPLIT_NAMES))
    save_table(
        tex, out / "paired_counts", csv_df=pc,
        header_groups=[("", 1)] + [(s, 2) for s in names] + [("", 2)],
        col_names=["Split"] + ["paired", "unpaired"] * 4 + ["pairs", "unpaired"],
    )

    tex = chk[["split", "n", "n_pairs", "n_unpaired", "paired_and_NEG", "unpaired_and_nonNEG",
               "gold_sigma_violations"]].copy()
    tex["split"] = tex["split"].map(SPLIT_NAMES)
    save_table(
        tex, out / "pairing_check", csv_df=chk,
        col_names=["Split", "Items", "Pairs", "Unpaired", r"Paired \& NEG", r"Unpaired \& non-NEG",
                   r"$\sigma$ violations"],
        escape_headers=False,
    )

    sub = lex[lex["split"].isin(FIG_SPLITS)].copy()
    tex = pd.DataFrame({
        "Split": sub["split"].map(SPLIT_NAMES),
        "Label": sub["label"],
        "n": sub["n"],
        "len1": [f"{m:.2f} $\\pm$ {s:.2f}" for m, s in zip(sub["len1_mean"], sub["len1_sd"])],
        "len2": [f"{m:.2f} $\\pm$ {s:.2f}" for m, s in zip(sub["len2_mean"], sub["len2_sd"])],
        "jac": sub["jaccard_mean"],
        "t2t1": sub["pct_t2_in_t1"],
        "t1t2": sub["pct_t1_in_t2"],
        "same": sub["pct_same_set"],
    })
    save_table(
        tex, out / "lexical_by_label", csv_df=lex,
        formats={"len1": str, "len2": str, "jac": "{:.3f}", "t2t1": "{:.1f}", "t1t2": "{:.1f}",
                 "same": "{:.1f}"},
        col_names=["Split", "Label", "n", "len text1", "len text2", "Jaccard",
                   "% t2 in t1", "% t1 in t2", "% equal"],
    )


# ---------------------------------------------------------------- samples
def _md_cell(x: object) -> str:
    return str(x).replace("|", "\\|").replace("\n", " ")


def md_table(df: pd.DataFrame) -> str:
    """Minimal GitHub markdown table (no tabulate dependency)."""
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(_md_cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def write_samples(train: pd.DataFrame, path: Path, n: int = 25, seed: int = 42) -> None:
    """`n` random train examples per label (pandas sample, random_state=seed)."""
    parts = [f"# Random train examples ({n} per label, seed {seed})\n",
             "Generated by `python -m src.data_audit`. Source: splits/track1_train_5fold.csv (all folds).\n"]
    for lab in LABELS:
        sub = train[train["label"] == lab].sample(n=n, random_state=seed)
        tbl = sub[["instance_id", "text1", "text2", "paired"]].reset_index(drop=True)
        tbl.insert(0, "#", range(1, len(tbl) + 1))
        parts.append(f"\n## {lab} ({LABEL_SHORT[lab]})\n\n{md_table(tbl)}\n")
    path.write_text("".join(parts), encoding="utf-8")


# ---------------------------------------------------------------- figures
def _label_boxplot(ax, data: list, positions, colors) -> None:
    bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True, showmeans=True,
                    whis=(5, 95), showfliers=False,
                    medianprops={"color": "#191919", "linewidth": 1.2},
                    meanprops={"marker": "o", "markersize": 4, "markerfacecolor": "white",
                               "markeredgecolor": "#191919"},
                    whiskerprops={"color": TEXT_SECONDARY, "linewidth": 0.8},
                    capprops={"color": TEXT_SECONDARY, "linewidth": 0.8})
    for patch, c in zip(bp["boxes"], colors):
        patch.set(facecolor=c, edgecolor="white", linewidth=1.0, alpha=0.9)


def plot_label_distribution(lc: pd.DataFrame, out: Path) -> None:
    """Grouped bars: % of each label per split."""
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    x = np.arange(len(lc))
    w = 0.2
    for i, lab in enumerate(LABELS):
        s = LABEL_SHORT[lab]
        ax.bar(x + (i - 1.5) * w, lc[f"pct_{s}"], width=w * 0.9, color=LABEL_COLORS[lab], label=s)
    ax.set_xticks(x, [f"{SPLIT_NAMES[k]}\n(n={n})" for k, n in zip(lc["split"], lc["n"])])
    ax.set_ylabel("% of items")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save_fig(fig, out / "fig_label_distribution")


def plot_len_diff(items: pd.DataFrame, out: Path) -> None:
    """One panel: mean +/- 1 SD of len(text1) - len(text2) (tokens) per label.

    Train (all folds) = filled circle, dev = hollow square, side by side per label.
    Mean +/- SD instead of a box plot: the differences are small integers, so quartiles
    coincide (e.g. train FWD has Q1 = Q3 = 1) and boxes collapse to lines.
    """
    fig, ax = plt.subplots(figsize=(6.0, 2.6))
    ax.axhline(0, color=TEXT_SECONDARY, linewidth=0.6, zorder=0)
    style = {
        FIG_SPLITS[0]: {"dx": -0.12, "marker": "o", "hollow": False},
        FIG_SPLITS[1]: {"dx": 0.12, "marker": "s", "hollow": True},
    }
    for key in FIG_SPLITS:
        sub = items[items["split"] == key]
        st = style[key]
        for i, lab in enumerate(LABELS):
            d = sub.loc[sub["label"] == lab, "len_diff"]
            c = LABEL_COLORS[lab]
            ax.errorbar(i + st["dx"], d.mean(), yerr=d.std(), fmt=st["marker"], markersize=7,
                        color=c, ecolor=c, elinewidth=1.5, capsize=3, capthick=1.5,
                        markerfacecolor="white" if st["hollow"] else c, markeredgewidth=1.5)
    ax.set_xticks(range(len(LABELS)), [LABEL_SHORT[l] for l in LABELS])
    ax.set_xlim(-0.5, len(LABELS) - 0.5)
    ax.set_ylabel("len(text1) − len(text2)\n(tokens, mean ± 1 SD)")
    legend_handles = [
        plt.Line2D([], [], linestyle="none", marker=style[k]["marker"], markersize=7, color="#666666",
                   markerfacecolor="white" if style[k]["hollow"] else "#666666", markeredgewidth=1.5,
                   label=SPLIT_NAMES[k])
        for k in FIG_SPLITS
    ]
    ax.legend(handles=legend_handles, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    save_fig(fig, out / "fig_len_diff")


def plot_jaccard(items: pd.DataFrame, out: Path) -> None:
    """Box plots of token-set Jaccard overlap per label, train vs dev."""
    fig, axes = plt.subplots(1, len(FIG_SPLITS), figsize=(6.0, 2.4), sharey=True)
    for ax, key in zip(axes, FIG_SPLITS):
        sub = items[items["split"] == key]
        _label_boxplot(ax, [sub.loc[sub["label"] == l, "jaccard"] for l in LABELS], range(4),
                       [LABEL_COLORS[l] for l in LABELS])
        ax.set_xticks(range(4), [LABEL_SHORT[l] for l in LABELS])
        ax.set_title(SPLIT_NAMES[key])
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Jaccard (token sets)")
    fig.tight_layout()
    save_fig(fig, out / "fig_jaccard")


def plot_subset_flags(lex: pd.DataFrame, out: Path) -> None:
    """Grouped bars: % of items whose text2 token set is in text1's, and vice versa.

    Equal token sets (<= 1.2% of items in every split/label) are left to the table.
    """
    flags = [("pct_t2_in_t1", "text2 tokens\n⊆ text1 tokens"), ("pct_t1_in_t2", "text1 tokens\n⊆ text2 tokens")]
    fig, axes = plt.subplots(1, len(FIG_SPLITS), figsize=(6.0, 2.6), sharey=True)
    x = np.arange(len(flags))
    w = 0.2
    for ax, key in zip(axes, FIG_SPLITS):
        sub = lex[lex["split"] == key].set_index("label")
        for i, lab in enumerate(LABELS):
            s = LABEL_SHORT[lab]
            ax.bar(x + (i - 1.5) * w, [sub.loc[s, f] for f, _ in flags], width=w * 0.9,
                   color=LABEL_COLORS[lab], label=s)
        ax.set_xticks(x, [name for _, name in flags])
        ax.set_title(SPLIT_NAMES[key])
        ax.set_ylim(0, 60)
    axes[0].set_ylabel("% of items")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save_fig(fig, out / "fig_subset_flags")


# ---------------------------------------------------------------- summary
def write_summary(lc, pc, chk, lex, out: Path) -> None:
    """Key numbers in markdown (no prose beyond statements of the numbers)."""
    dev = chk.set_index("split").loc["dev"]
    holds = "HOLDS" if dev["paired_iff_nonNEG"] else "DOES NOT HOLD"
    L = ["# Data statistics: DiCo-NLI Track 1 (English)", "",
         "Generated by `python -m src.data_audit`; do not edit by hand.", "",
         "## Dev pairing check (labels from dev reference.csv)", "",
         f"- **On dev, `paired <=> label != NEGATIVE_OTHER` {holds}.** "
         f"Exceptions: {int(dev['exceptions'])} of {int(dev['n'])} items "
         f"({int(dev['paired_and_NEG'])} paired NEG items, {int(dev['unpaired_and_nonNEG'])} unpaired non-NEG items).",
         f"- Dev: {int(dev['n'])} items = {int(dev['n_pairs'])} reversible pairs ({int(dev['n_paired_items'])} items) "
         f"+ {int(dev['n_unpaired'])} unpaired items; {int(dev['gold_sigma_violations'])} gold sigma violations "
         f"in pairs; {int(dev['rev_id_twin_missing'])} reverse ids without twin.", "",
         "## Pairing check, all splits", "",
         md_table(chk), "",
         "## Label counts", "",
         md_table(lc), "",
         "## Paired / unpaired items per label", "",
         md_table(pc), "",
         "## Token length and lexical overlap per label (mean; % of items)", ""]
    cols = ["split", "label", "n", "len1_mean", "len2_mean", "len_diff_mean", "jaccard_mean", "pct_t2_in_t1",
            "pct_t1_in_t2", "pct_same_set"]
    L += [md_table(lex[cols].round(2)), "",
          "## Definitions", "",
          "- Splits: train_all = all 5 folds of splits/track1_train_5fold.csv; train_f1-4 = folds 1-4 "
          "(training data for fold-0 runs); val_f0 = fold 0; dev = official dev reference.csv.",
          "- paired = the item's reverse_pair_id twin is present in the same split.",
          "- Tokens: lowercase, regex `\\w+` (punctuation dropped). Jaccard and subset flags use token sets; "
          "equal sets count as subsets in both directions.",
          "- Figures: box = IQR, line = median, o = mean, whiskers = 5th-95th percentile, outliers hidden. "
          "fig_len_diff: mean ± 1 SD; train (all folds) = filled circle, dev = hollow square.", ""]
    (out / "summary.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split_csv", default="splits/track1_train_5fold.csv")
    ap.add_argument("--dev_ref", default="SemEval-2027-Task-2-DiCo-NLI/final_data/dev/dico_nli_dev_track1_reference.csv")
    ap.add_argument("--out_dir", default="results/data_stats")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    apply_style()

    splits = load_splits(args.split_csv, args.dev_ref)
    lc, pc, chk = label_counts(splits), paired_counts(splits), pairing_check(splits)
    items = item_features(splits)
    lex = lexical_by_label(items)

    write_tables(lc, pc, chk, lex, out)
    write_samples(splits["train_all"], out / "samples.md")
    plot_label_distribution(lc, out)
    plot_len_diff(items, out)
    plot_jaccard(items, out)
    plot_subset_flags(lex, out)
    write_summary(lc, pc, chk, lex, out)

    print(chk.to_string(index=False))
    print(f"\nwrote {len(list(out.iterdir()))} files to {out}/")


if __name__ == "__main__":
    main()
