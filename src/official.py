"""Thin wrapper around the official DiCo-NLI scorer CLI (no torch dependency).

The official scorer is the source of truth for every reported number.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

OFFICIAL_REPO = Path("SemEval-2027-Task-2-DiCo-NLI")
DEV_REF = OFFICIAL_REPO / "final_data/dev/dico_nli_dev_track1_reference.csv"
DEV_INPUT = OFFICIAL_REPO / "final_data/dev/dico_nli_dev_track1_participant_labeled.csv"


def official_score(pred_csv: str | Path, out_dir: str | Path, gold_csv: str | Path = DEV_REF,
                   repo_dir: str | Path = OFFICIAL_REPO) -> dict:
    """Score `pred_csv` (instance_id,label) with the official CLI; write scores.{json,txt} to `out_dir`.

    Returns the parsed scores.json. Raises RuntimeError if the scorer fails.
    """
    cmd = [sys.executable, "-m", "evaluation_functions",
           "--gold", str(Path(gold_csv).resolve()),
           "--predictions", str(Path(pred_csv).resolve()),
           "--output-dir", str(Path(out_dir).resolve())]
    res = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"official scorer failed on {pred_csv}:\n{res.stderr}")
    return json.loads((Path(out_dir) / "scores.json").read_text())
