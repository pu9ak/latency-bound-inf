import json
import subprocess
from pathlib import Path

import pytest

from visualizer import lab

TRIAL = """
id = "t"
question = "q"
config = "configs/x.toml"
bundle = "/b"
[measurement]
kind = "ncu-warm"
group = "g|1|2"
plan = "/p.json"
metric = "l2_hit_pct"
repeats = 2
seed = 7
[[conditions]]
name = "treatment"
cell = "busy"
[[conditions]]
name = "control"
cell = "idle"
[[predictions]]
name = "control higher"
kind = "difference"
a = "control"
b = "treatment"
low = 3.0
high = 100.0
[[predictions]]
name = "treatment level"
kind = "range"
condition = "treatment"
low = 89.0
high = 93.0
"""

HEADER = '"Kernel Name","lts__t_sector_hit_rate.pct"\n"","%"\n'


def write_trial(tmp_path: Path, text: str = TRIAL) -> Path:
    path = tmp_path / "t.toml"
    path.write_text(text)
    return path


def test_the_run_order_covers_every_pair_once_and_depends_only_on_the_seed(tmp_path):
    trial = lab.load(write_trial(tmp_path))
    order = lab.schedule(trial)
    assert sorted(order) == [("control", 1), ("control", 2), ("treatment", 1), ("treatment", 2)]
    assert lab.schedule(trial) == order


def test_a_prediction_naming_an_unknown_condition_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown condition"):
        lab.load(write_trial(tmp_path, TRIAL.replace('a = "control"', 'a = "nope"')))


def test_an_uncommitted_trial_is_refused(tmp_path, monkeypatch):
    path = lab.REPO / "lab" / "t.toml"
    monkeypatch.setattr(
        lab, "git", lambda *args: subprocess.CompletedProcess(args, 1, stdout="", stderr="")
    )
    with pytest.raises(SystemExit, match="not committed"):
        lab.registration(path)


def test_result_checks_each_prediction_from_the_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB_DIR", tmp_path / "lab")
    path = write_trial(tmp_path)
    trial = lab.load(path)
    d = lab.trial_dir(trial)
    d.mkdir(parents=True)
    runs = []
    for name, k, hit in [("treatment", 1, 91.0), ("treatment", 2, 91.4), ("control", 1, 97.0),
                         ("control", 2, 97.2)]:  # fmt: skip
        run_dir = tmp_path / f"{name}-{k}"
        run_dir.mkdir()
        (run_dir / "g_1_2.raw.csv").write_text(HEADER + f'"g",{hit}\n')
        runs.append({"condition": name, "repeat": k, "run_dir": str(run_dir), "exit": 0})
    (d / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
    r = lab.result(path)
    assert r["means"] == pytest.approx({"treatment": 91.2, "control": 97.1})
    verdicts = {c["name"]: c["verdict"] for c in r["predictions"]}
    assert verdicts == {"control higher": "met", "treatment level": "met"}


def test_a_condition_short_of_its_repeats_is_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(lab, "LAB_DIR", tmp_path / "lab")
    path = write_trial(tmp_path)
    d = lab.trial_dir(lab.load(path))
    d.mkdir(parents=True)
    run_dir = tmp_path / "one"
    run_dir.mkdir()
    (run_dir / "g_1_2.raw.csv").write_text(HEADER + '"g",91.0\n')
    run = {"condition": "treatment", "repeat": 1, "run_dir": str(run_dir), "exit": 0}
    (d / "runs.jsonl").write_text(json.dumps(run) + "\n")
    verdicts = {c["name"]: c["verdict"] for c in lab.result(path)["predictions"]}
    assert verdicts == {"control higher": "incomplete", "treatment level": "incomplete"}
