"""Tests for the R4 grid generator, the artifact sync, and the run_summary best-epoch record."""

import json
import re
import shutil
import subprocess

import pytest

from scripts.colab_sync import sync_run
from scripts.make_grid import LAMBDAS, SEEDS, bash_script, grid, run_name, train_cmd


def test_grid_has_12_runs_with_claude_md_names():
    runs = grid()
    assert len(runs) == len(LAMBDAS) * len(SEEDS) == 12
    names = [r["name"] for r in runs]
    assert len(set(names)) == 12
    assert all(re.fullmatch(r"js_l(0|0\.1|0\.5|1)_f0_s(13|42|2027)", n) for n in names)
    assert run_name(0.5, 13) == "js_l0.5_f0_s13" and run_name(0.0, 42) == "js_l0_f0_s42"
    assert [r["seed"] for r in runs[:4]] == [13] * 4  # seed-major order


def test_train_cmd_uses_existing_defaults():
    cmd = train_cmd({"name": "js_l0.1_f0_s2027", "lambda": 0.1, "seed": 2027, "fold": 0})
    for flag in ["--epochs 6", "--batch_size 16", "--lr 2e-5", "--use_class_weights", "--val_fold 0",
                 "--seed 2027", "--lambda_cons 0.1", "--out_dir outputs/js_l0.1_f0_s2027",
                 "--model_name microsoft/deberta-v3-base"]:
        assert flag in cmd


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash not available")
def test_bash_script_is_valid_and_resumable(tmp_path):
    script = bash_script("/content/drive/MyDrive/NLP-SemEval2027")
    path = tmp_path / "run_grid.sh"
    path.write_text(script)
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    for r in grid():
        assert f"/content/drive/MyDrive/NLP-SemEval2027/results/runs/{r['name']}/run_summary.json" in script
        assert f"python scripts/colab_sync.py {r['name']} --drive_dir" in script
    assert "set -uo pipefail" in script


def _fake_run(outputs, name, complete=True):
    run = outputs / name
    (run / "official_scores_std").mkdir(parents=True)
    (run / "official_scores_sym").mkdir()
    for f in ["run_summary.json", "dev_probs_full.csv", "dev_pred_std.csv", "dev_pred_sym.csv", "train.log",
              "official_scores_std/scores.json", "official_scores_std/scores.txt",
              "official_scores_sym/scores.txt"]:
        (run / f).write_text("x")
    if complete:
        (run / "official_scores_sym/scores.json").write_text("{}")
    (run / "best_model.pt").write_bytes(b"\0" * 1024)
    return run


def test_sync_copies_small_artifacts_only(tmp_path):
    outputs, results, drive = tmp_path / "outputs", tmp_path / "results/runs", tmp_path / "drive"
    _fake_run(outputs, "js_l0_f0_s13")
    dests = sync_run("js_l0_f0_s13", outputs, results, drive)
    assert dests == [results / "js_l0_f0_s13", drive / "results/runs/js_l0_f0_s13"]
    for d in dests:
        files = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        assert files == sorted([
            "run_summary.json", "dev_probs_full.csv", "dev_pred_std.csv", "dev_pred_sym.csv", "train.log",
            "official_scores_std/scores.json", "official_scores_std/scores.txt",
            "official_scores_sym/scores.json", "official_scores_sym/scores.txt",
        ])
        assert not list(d.rglob("*.pt"))
    assert sorted(p.name for p in results.iterdir()) == ["js_l0_f0_s13"]  # no staging/tmp leftovers
    # re-sync replaces in place
    sync_run("js_l0_f0_s13", outputs, results, drive)
    assert sorted(p.name for p in results.iterdir()) == ["js_l0_f0_s13"]


def test_sync_refuses_incomplete_run(tmp_path):
    outputs, results = tmp_path / "outputs", tmp_path / "results/runs"
    _fake_run(outputs, "js_l1_f0_s42", complete=False)
    with pytest.raises(FileNotFoundError):
        sync_run("js_l1_f0_s42", outputs, results)
    assert not (results / "js_l1_f0_s42").exists()


def test_best_epoch_record_picks_selected_epoch():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from src.train_baseline import best_epoch_record

    history = [{"epoch": e, "val_std": {"hard_cons": e / 10}, "val_sym": {"hard_cons": e / 20}} for e in (1, 2, 3)]
    rec = best_epoch_record(history, 2)
    assert rec["best_epoch"] == 2
    assert rec["best_val_std"] == {"hard_cons": 0.2} and rec["best_val_sym"] == {"hard_cons": 0.1}
    json.dumps(rec)  # serializable
