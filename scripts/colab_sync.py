"""Copy a finished run's small artifacts (never checkpoints) to results/runs/<name>/ and, optionally, Drive.

    python scripts/colab_sync.py js_l0.5_f0_s13 [more names ...] [--drive_dir DIR]

Copied: run_summary.json, dev_probs_full.csv, dev_pred_{std,sym}.csv, train.log (if present),
official_scores_{std,sym}/ (scores.json, scores.txt). The run must be complete (summary, probs
and both official score files exist), otherwise nothing is copied and the exit code is 1.
Each destination is written to a temporary folder first and renamed at the end, so a
run_summary.json in the destination means the copy finished.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

SMALL_FILES = ("run_summary.json", "dev_probs_full.csv", "dev_pred_std.csv", "dev_pred_sym.csv", "train.log")
SCORE_DIRS = ("official_scores_std", "official_scores_sym")
REQUIRED = ("run_summary.json", "dev_probs_full.csv",
            "official_scores_std/scores.json", "official_scores_sym/scores.json")
NEVER_COPY = ("*.pt", "*.bin", "*.safetensors")


def _copy_tree_atomic(src: Path, dst: Path) -> None:
    """Copy directory `src` to `dst` via `<dst>.tmp`, replacing any existing `dst`."""
    tmp = dst.with_name(dst.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    shutil.copytree(src, tmp, ignore=shutil.ignore_patterns(*NEVER_COPY))
    if dst.exists():
        shutil.rmtree(dst)
    tmp.rename(dst)


def sync_run(name: str, outputs_dir: str | Path = "outputs", results_dir: str | Path = "results/runs",
             drive_dir: str | Path | None = None) -> list[Path]:
    """Copy run `name` from `outputs_dir` to `results_dir/name` (and `drive_dir/results/runs/name`).

    Returns the destination folders. Raises FileNotFoundError if the run is incomplete.
    """
    src = Path(outputs_dir) / name
    missing = [r for r in REQUIRED if not (src / r).is_file()]
    if missing:
        raise FileNotFoundError(f"{name}: run is incomplete, missing {missing} in {src}")

    staging = Path(outputs_dir) / f".{name}.staging"  # in git-ignored outputs/, never in results/
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for f in SMALL_FILES:
        if (src / f).is_file():
            shutil.copy2(src / f, staging / f)
    for d in SCORE_DIRS:
        shutil.copytree(src / d, staging / d, ignore=shutil.ignore_patterns(*NEVER_COPY))

    dests = [Path(results_dir) / name]
    if drive_dir:
        dests.append(Path(drive_dir) / "results" / "runs" / name)
    for dst in dests:
        dst.parent.mkdir(parents=True, exist_ok=True)
        _copy_tree_atomic(staging, dst)
    shutil.rmtree(staging)
    return dests


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("names", nargs="+", help="run names, e.g. js_l0.5_f0_s13")
    ap.add_argument("--outputs_dir", default="outputs")
    ap.add_argument("--results_dir", default="results/runs")
    ap.add_argument("--drive_dir", default=None, help="also copy to <drive_dir>/results/runs/<name>/")
    args = ap.parse_args()
    status = 0
    for name in args.names:
        try:
            for dst in sync_run(name, args.outputs_dir, args.results_dir, args.drive_dir):
                print(f"[synced] {name} -> {dst}")
        except FileNotFoundError as exc:
            print(f"[sync FAILED] {exc}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
