"""R5 results collector: main table and lambda sweep, generated from results/runs/*/ only.

Run from the repo root:  python -m src.collect

Reads every results/runs/<name>/ (run_summary.json + official_scores_{std,sym}/scores.json) and writes:
  results/main_table.{csv,tex}          rows B0, B1, B2 (lambda=0) std / +sym, JS(selected lambda) std / +sym;
                                        dev weighted F1, SoftCons, HardCons as mean +/- std over seeds
  results/lambda_sweep.csv              one row per (lambda, seed, mode): validation and dev metrics
  results/lambda_sweep_summary.{csv,tex} mean +/- std over seeds per (lambda, mode)
  results/lambda_selection.json         the selection rule, the per-lambda validation means, the choice

Lambda selection uses VALIDATION (fold 0) numbers only, never dev (LAMBDA_RULE below).
Every dev number comes from the official scorer's scores.json. std = sample std (ddof = 1).
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.tables import save_table

METRICS = ("weighted_f1", "soft_cons", "hard_cons")
SEEDS = (13, 42, 2027)
LAMBDA_RULE = (
    "Fixed before looking at dev. Among lambdas with all 3 seeds: highest mean validation HardCons "
    "(run_summary best_val_std, fold 0, standard inference) over seeds 13, 42, 2027; if tied at 4 decimals, "
    "highest mean validation composite 0.5 * (weighted F1 + HardCons) (also compared at 4 decimals); "
    "if still tied, the smaller lambda. The selected lambda is used for both JS std and JS + sym rows."
)
NAME_PATTERNS = {
    "js": re.compile(r"^js_l(?P<lam>\d+(?:\.\d+)?)_f(?P<fold>\d+)_s(?P<seed>\d+)$"),
    "b0_majority": re.compile(r"^b0_majority$"),
    "b0_random": re.compile(r"^b0_random_s(?P<seed>\d+)$"),
    "b1": re.compile(r"^b1_lexlr$"),
}


# ---------------------------------------------------------------- loading
def parse_run_name(name: str) -> dict | None:
    """Family and parameters of a run folder name, or None if it is not a known run."""
    for family, pat in NAME_PATTERNS.items():
        m = pat.match(name)
        if m:
            g = m.groupdict()
            return {"family": family,
                    "lambda": float(g["lam"]) if "lam" in g else None,
                    "fold": int(g["fold"]) if "fold" in g else 0,
                    "seed": int(g["seed"]) if "seed" in g else None}
    return None


def load_runs(runs_dir: str | Path) -> pd.DataFrame:
    """One row per (run, mode) with validation metrics (from run_summary) and dev metrics (official)."""
    rows = []
    for run_dir in sorted(Path(runs_dir).iterdir()):
        info = parse_run_name(run_dir.name) if run_dir.is_dir() else None
        if info is None or not (run_dir / "run_summary.json").is_file():
            if run_dir.is_dir():
                warnings.warn(f"skipping {run_dir} (unknown name or no run_summary.json)")
            continue
        summary = json.loads((run_dir / "run_summary.json").read_text())
        modes = summary.get("modes", ["std", "sym"])  # grid runs always have both
        for mode in modes:
            dev = json.loads((run_dir / f"official_scores_{mode}" / "scores.json").read_text())
            val = summary.get(f"best_val_{mode}") or {}
            rows.append({
                "run": run_dir.name, **info, "mode": mode,
                "best_epoch": summary.get("best_epoch"),
                **{f"val_{k}": val.get(k, np.nan) for k in METRICS},
                "val_composite": 0.5 * (val["weighted_f1"] + val["hard_cons"]) if val else np.nan,
                **{f"dev_{k}": dev[k] for k in METRICS},
            })
    df = pd.DataFrame(rows)
    for c in ("seed", "fold", "best_epoch"):  # B0/B1 have no seed or epoch: keep integers, not floats
        df[c] = df[c].astype("Int64")
    return df


# ---------------------------------------------------------------- lambda selection
def lambda_validation_means(js: pd.DataFrame) -> pd.DataFrame:
    """Per lambda: number of seeds and mean validation HardCons / composite (std mode only)."""
    std = js[js["mode"] == "std"]
    g = std.groupby("lambda")
    return pd.DataFrame({
        "n_seeds": g["seed"].nunique(),
        "seeds": g["seed"].apply(lambda s: sorted(int(x) for x in s)),
        "val_hard_cons_mean": g["val_hard_cons"].mean(),
        "val_composite_mean": g["val_composite"].mean(),
    }).reset_index()


def select_lambda(means: pd.DataFrame, n_seeds: int = len(SEEDS)) -> float:
    """Apply LAMBDA_RULE to the output of lambda_validation_means."""
    eligible = means[means["n_seeds"] == n_seeds]
    if eligible.empty:
        raise ValueError(f"no lambda has all {n_seeds} seeds")
    key = eligible.assign(
        k1=eligible["val_hard_cons_mean"].round(4),
        k2=eligible["val_composite_mean"].round(4),
        k3=-eligible["lambda"],
    ).sort_values(["k1", "k2", "k3"], ascending=False)
    return float(key.iloc[0]["lambda"])


# ---------------------------------------------------------------- aggregation
def aggregate(df: pd.DataFrame, prefix: str = "dev") -> dict:
    """Mean and sample std (ddof=1; NaN for one run) of the 3 metrics, plus the run count."""
    out = {"n_runs": len(df)}
    for k in METRICS:
        vals = df[f"{prefix}_{k}"].to_numpy(dtype=float)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else np.nan
    return out


def b1_sym_identical(runs_dir: Path) -> bool:
    """True if B1's symmetric predictions equal its standard predictions on every dev item."""
    p = pd.read_csv(runs_dir / "b1_lexlr" / "dev_probs_full.csv")
    return bool((p["pred_std"] == p["pred_sym"]).all())


def main_table(runs: pd.DataFrame, lam_star: float, runs_dir: Path) -> pd.DataFrame:
    """Rows of the main table (dev, official scorer, mean +/- std over seeds)."""
    js = runs[runs["family"] == "js"]
    fmt = lambda x: f"{x:g}"
    sel = lambda fam, mode: runs[(runs["family"] == fam) & (runs["mode"] == mode)]
    b1_note = ("deterministic (single run); symmetric inference gives identical predictions on all dev items"
               if b1_sym_identical(runs_dir) else "deterministic (single run); std inference only")
    js_note = f"lambda selected on validation (fold 0): {fmt(lam_star)}"
    if lam_star == 0.0:
        js_note += " (= B2: consistency loss not selected)"
    specs = [
        ("B0", "Majority label", "std", None, sel("b0_majority", "std"), "always the majority training label (FWD; FWD/BWD tie broken by label order)"),
        ("B0", "Uniform random", "std", None, sel("b0_random", "std"), "seeds 13, 42, 2027"),
        ("B1", "Lexical LR", "std", None, sel("b1", "std"), b1_note),
        ("B2", "DeBERTa-v3-base CE", "std", 0.0, js[(js["lambda"] == 0.0) & (js["mode"] == "std")], "lambda = 0"),
        ("B2", "DeBERTa-v3-base CE + sym", "sym", 0.0, js[(js["lambda"] == 0.0) & (js["mode"] == "sym")], "lambda = 0, symmetric test-time averaging"),
        ("JS", f"+ JS consistency (lambda={fmt(lam_star)})", "std", lam_star,
         js[(js["lambda"] == lam_star) & (js["mode"] == "std")], js_note),
        ("JS", f"+ JS consistency (lambda={fmt(lam_star)}) + sym", "sym", lam_star,
         js[(js["lambda"] == lam_star) & (js["mode"] == "sym")], js_note + "; symmetric test-time averaging"),
    ]
    rows = []
    for row_id, method, mode, lam, df, note in specs:
        if df.empty:
            raise ValueError(f"no runs for main-table row {method!r}")
        rows.append({"row": row_id, "method": method, "mode": mode, "lambda": lam,
                     "seeds": " ".join(str(int(s)) for s in sorted(df["seed"].dropna())) or "-",
                     **aggregate(df), "note": note})
    return pd.DataFrame(rows)


def lambda_sweep(js: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-run sweep, per-lambda summary over seeds) for both modes, validation and dev."""
    cols = ["lambda", "seed", "mode", "run", "best_epoch"] + [f"val_{k}" for k in METRICS] + ["val_composite"] \
        + [f"dev_{k}" for k in METRICS]
    sweep = js[cols].sort_values(["mode", "lambda", "seed"]).reset_index(drop=True)
    summary = []
    for (mode, lam), g in sweep.groupby(["mode", "lambda"]):
        v, d = aggregate(g, "val"), aggregate(g, "dev")
        summary.append({"mode": mode, "lambda": lam, "n_seeds": v["n_runs"],
                        **{f"val_{k}": v[k] for k in v if k != "n_runs"},
                        **{f"dev_{k}": d[k] for k in d if k != "n_runs"}})
    return sweep, pd.DataFrame(summary)


# ---------------------------------------------------------------- writing
def same_mode_within_one_std(mt: pd.DataFrame) -> bool:
    """True if, for std and for sym rows separately, |mean(B2) - mean(JS)| <= max(std(B2), std(JS)) on all metrics."""
    for mode in ("std", "sym"):
        b2 = mt[(mt["row"] == "B2") & (mt["mode"] == mode)].iloc[0]
        js = mt[(mt["row"] == "JS") & (mt["mode"] == mode)].iloc[0]
        for k in METRICS:
            if abs(b2[f"{k}_mean"] - js[f"{k}_mean"]) > max(b2[f"{k}_std"], js[f"{k}_std"]):
                return False
    return True


def main_table_caption(mt: pd.DataFrame) -> str:
    """Caption text; the within-one-std note is written only if the check above passes."""
    cap = (r"Dev set, official scorer, $\times$100: mean $\pm$ sample standard deviation over seeds 13, 42, 2027 "
           r"(majority and B1 are single deterministic runs). $\lambda$ for JS was selected on validation fold 0. ")
    if same_mode_within_one_std(mt):
        cap += (r"Differences between B2 and JS under the same inference (std vs.\ std, + sym vs.\ + sym) "
                r"are within one seed standard deviation on all three metrics.")
    else:
        warnings.warn("B2 vs JS differences exceed one seed std somewhere; caption note omitted")
    return cap


def pm(mean: float, std: float, scale: float = 100.0, nd: int = 2) -> str:
    """'81.03 $\\pm$ 0.45' (x100); just the mean when std is NaN (single run)."""
    if np.isnan(std):
        return f"{mean * scale:.{nd}f}"
    return f"{mean * scale:.{nd}f} $\\pm$ {std * scale:.{nd}f}"


def write_outputs(runs: pd.DataFrame, out_dir: Path, runs_dir: Path) -> dict:
    js = runs[runs["family"] == "js"]
    means = lambda_validation_means(js)
    lam_star = select_lambda(means)

    selection = {
        "rule": LAMBDA_RULE,
        "selected_lambda": lam_star,
        "per_lambda_validation": [
            {"lambda": float(r["lambda"]), "n_seeds": int(r["n_seeds"]), "seeds": r["seeds"],
             "val_hard_cons_mean": round(float(r["val_hard_cons_mean"]), 6),
             "val_composite_mean": round(float(r["val_composite_mean"]), 6)}
            for _, r in means.iterrows()
        ],
        "uses_dev": False,
    }
    (out_dir / "lambda_selection.json").write_text(json.dumps(selection, indent=2) + "\n")

    mt = main_table(runs, lam_star, runs_dir)
    mt_csv = mt.copy()
    for c in mt_csv.columns:
        if c.endswith(("_mean", "_std")):
            mt_csv[c] = mt_csv[c].round(6)
    tex = pd.DataFrame({"": mt["row"], "n": mt["n_runs"],
                        "Method": [re.sub(r"lambda=([\d.]+)", r"$\\lambda{=}\1$", m) for m in mt["method"]]})
    tex = tex[["", "Method", "n"]]
    for k, name in zip(METRICS, ["Weighted F1", "SoftCons", "HardCons"]):
        tex[name] = [pm(m, s) for m, s in zip(mt[f"{k}_mean"], mt[f"{k}_std"])]  # no bold: see caption
    save_table(tex, out_dir / "main_table", csv_df=mt_csv,
               formats={c: str for c in ["Method", "Weighted F1", "SoftCons", "HardCons"]}, col_align="llrccc")
    tex_path = out_dir / "main_table.tex"
    tabular = tex_path.read_text().split("\n", 1)[1]  # drop save_table's header comment; re-added below
    tex_path.write_text(
        f"% generated by src/collect.py -- do not edit by hand\n"
        f"% Selected lambda = {lam_star:g}. Rule: {LAMBDA_RULE}\n"
        "\\begin{table}[t]\n\\centering\n\\small\n" + tabular
        + f"\\caption{{{main_table_caption(mt)}}}\n\\label{{tab:main}}\n\\end{{table}}\n")

    sweep, sweep_sum = lambda_sweep(js)
    sweep.round(6).to_csv(out_dir / "lambda_sweep.csv", index=False)
    st = sweep_sum.sort_values(["mode", "lambda"])
    tex = pd.DataFrame({"Mode": st["mode"], "$\\lambda$": [f"{x:g}" for x in st["lambda"]]})
    for split in ("val", "dev"):
        for k, name in zip(METRICS, ["F1", "Soft", "Hard"]):
            tex[f"{split} {name}"] = [pm(m, s, nd=1) for m, s in zip(st[f"{split}_{k}_mean"], st[f"{split}_{k}_std"])]
    save_table(tex, out_dir / "lambda_sweep_summary", csv_df=sweep_sum.round(6),
               formats={c: str for c in tex.columns[2:]}, col_align="llcccccc",
               header_groups=[("", 2), ("Validation (fold 0)", 3), ("Dev", 3)],
               col_names=["Mode", "$\\lambda$", "F1", "Soft", "Hard", "F1", "Soft", "Hard"], escape_headers=False)
    return {"lambda": lam_star, "main_table": mt, "sweep": sweep, "means": means}


# ---------------------------------------------------------------- README blocks
def main_table_markdown(mt: pd.DataFrame) -> str:
    """Markdown version of the main table (x100, mean +/- sample std over seeds)."""
    lines = ["| | Method | n | Weighted F1 | SoftCons | HardCons |", "|---|---|---|---|---|---|"]
    for _, r in mt.iterrows():
        cells = [pm(r[f"{k}_mean"], r[f"{k}_std"]).replace(r" $\pm$ ", " ± ") for k in METRICS]
        method = r["method"].replace("lambda=", "λ=")
        lines.append(f"| {r['row']} | {method} | {r['n_runs']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def runs_summary(runs_dir: Path) -> pd.DataFrame:
    """Hardware, software and runtime of every run, from its run_summary.json."""
    rows = []
    for run_dir in sorted(Path(runs_dir).iterdir()):
        if parse_run_name(run_dir.name) is None or not (run_dir / "run_summary.json").is_file():
            continue
        s = json.loads((run_dir / "run_summary.json").read_text())
        env = s.get("env", {})
        rows.append({"run": run_dir.name, "hardware": env.get("gpu") or "CPU (local)",
                     "python": env.get("python"), "torch": env.get("torch"),
                     "runtime_min": round(s.get("runtime_sec", {}).get("total", np.nan) / 60, 1),
                     "best_epoch": s.get("best_epoch"), "git_commit": (env.get("git_commit") or "")[:7]})
    return pd.DataFrame(rows)


def runs_markdown(rs: pd.DataFrame) -> str:
    lines = ["| Run | Hardware | Python | torch | Runtime (min) | Best epoch | Code commit |",
             "|---|---|---|---|---|---|---|"]
    for _, r in rs.iterrows():
        be = "-" if pd.isna(r["best_epoch"]) else int(r["best_epoch"])
        torch_v = "-" if pd.isna(r["torch"]) or not r["torch"] else r["torch"]
        minutes = "<0.1" if r["runtime_min"] < 0.1 else f"{r['runtime_min']:.1f}"
        lines.append(f"| {r['run']} | {r['hardware']} | {r['python']} | {torch_v} | {minutes} | {be} | "
                     f"{r['git_commit']} |")
    return "\n".join(lines)


def update_readme_block(readme: Path, name: str, content: str) -> bool:
    """Replace the text between the README markers of block `name`. Returns False if the markers are missing."""
    begin = f"<!-- BEGIN {name} (generated by src/collect.py; do not edit by hand) -->"
    end = f"<!-- END {name} -->"
    text = readme.read_text(encoding="utf-8")
    if begin not in text or end not in text:
        warnings.warn(f"{readme}: markers for block {name!r} not found; README not updated")
        return False
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    readme.write_text(f"{head}{begin}\n{content}\n{end}{tail}", encoding="utf-8")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs_dir", default="results/runs")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--readme", default="README.md", help="README whose generated blocks are refreshed")
    args = ap.parse_args()
    runs_dir, out_dir = Path(args.runs_dir), Path(args.out_dir)
    runs = load_runs(runs_dir)
    res = write_outputs(runs, out_dir, runs_dir)
    rs = runs_summary(runs_dir)
    rs.to_csv(out_dir / "runs_summary.csv", index=False)
    readme = Path(args.readme)
    refreshed = readme.exists() and all([
        update_readme_block(readme, "main_table", main_table_markdown(res["main_table"])),
        update_readme_block(readme, "runs", runs_markdown(rs))])
    print(f"selected lambda = {res['lambda']:g}  (validation only)")
    print(res["means"].to_string(index=False))
    print(f"wrote {out_dir}/main_table.{{csv,tex}}, lambda_sweep.csv, lambda_sweep_summary.{{csv,tex}}, "
          f"lambda_selection.json, runs_summary.csv; README blocks "
          + ("refreshed" if refreshed else f"NOT refreshed ({readme} missing or without markers)"))


if __name__ == "__main__":
    main()
