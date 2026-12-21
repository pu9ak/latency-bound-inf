import json
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import pytest

from harness import config as config_module
from harness.device import read_device_samples
from harness.records import read_records
from harness.sweep import check_sweep_config, controller_command, run_sweep, sweep_summaries

REPO = Path(__file__).resolve().parents[2]


def sweep_config(tmp_path: Path, cells: str) -> Path:
    """A dummy-engine config that runs in a second or two: 0.1 s sleeps, a few frames per cell."""
    path = tmp_path / "sweep.toml"
    path.write_text(
        f"""
[harness]
runs_dir = "{tmp_path / "runs"}"
warmup_frames = 1
start_delay_s = 0.1
sampler_interval_s = 0.01
preflight_window_s = 0.1

[model]
name = "dummy"
quant = "n/a"
prompt = "unused"
max_tokens = 1
labels = ["keep"]

[dummy]
kind = "constant"
low_s = 0.1
high_s = 0.1
seed = 0

[tiles]
synthetic_count = 2
image_size = 8
{cells}
"""
    )
    return path


TWO_PERIODS = """
[[cells]]
id = "T0.05"
cadence_s = 0.05
frames = 6

[[cells]]
id = "T0.3"
cadence_s = 0.3
frames = 4
"""


def test_a_sweep_may_only_vary_the_period_and_frame_count(tmp_path):
    config = config_module.load(sweep_config(tmp_path, TWO_PERIODS))
    check_sweep_config(config)
    in_a_container = replace(config.cells[0], id="x", cadence_s=1.0, placement="container")
    with pytest.raises(ValueError, match="placement"):
        check_sweep_config(replace(config, cells=[*config.cells, in_a_container]))
    same_period = TWO_PERIODS + '\n[[cells]]\nid = "again"\ncadence_s = 0.3\nframes = 2\n'
    with pytest.raises(ValueError, match="same period"):
        check_sweep_config(config_module.load(sweep_config(tmp_path, same_period)))


def test_the_controller_runs_every_cell_into_the_sweep_directory(tmp_path):
    command = controller_command(Path("configs/period_sweep.toml"), tmp_path, "llama", 90.0)
    assert command == [
        sys.executable,
        "-m",
        "harness.controller",
        "configs/period_sweep.toml",
        "--engine",
        "llama",
        "--runs-dir",
        str(tmp_path),
        "--max-minutes",
        "90.0",
    ]


@pytest.fixture
def quiet_gpu(tmp_path, monkeypatch):
    # The sweep runs its dummy controller in a subprocess. Keep GPU load
    # independent of the physical machine. test_preflight covers busy GPUs.
    import os

    tool = tmp_path / "nvidia-smi"
    tool.write_text(
        '#!/bin/sh\ncase "$*" in *-lms=*) while true; do echo 0; sleep 0.05; done;; esac\n'
    )
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=os.pathsep)


def test_a_dummy_sweep_gives_one_result_per_period(tmp_path, monkeypatch, quiet_gpu):
    monkeypatch.chdir(REPO)  # the controller runs as `python -m harness.controller`
    sweep_dir = run_sweep(sweep_config(tmp_path, TWO_PERIODS), "dummy", None)
    summaries, skipped = sweep_summaries(sweep_dir)

    assert skipped == {}
    assert [s["period_s"] for s in summaries] == [0.05, 0.3]
    fast, slow = summaries
    # 0.1 s sleeps: at T = 0.05 s the mailbox overwrites frames, at 0.3 s it never does.
    assert fast["outcomes"]["overwritten"] > 0
    assert fast["deadline_misses"]["by_reason"]["overwritten"] == fast["outcomes"]["overwritten"]
    assert slow["outcomes"] == {"ok": 4, "overwritten": 0, "error": 0}
    assert "stages_ms" in slow and "tail_ms" in slow


def test_the_first_frame_waits_one_period_after_warm_up(tmp_path, monkeypatch, quiet_gpu):
    monkeypatch.chdir(REPO)
    sweep_dir = run_sweep(sweep_config(tmp_path, TWO_PERIODS), "dummy", None)
    for cell_dir in sorted(sweep_dir.iterdir()):
        manifest = json.loads((cell_dir / "manifest.json").read_text())
        first = min(r.t_arrival for r in read_records(cell_dir / "records.jsonl"))
        sampler_start = read_device_samples(cell_dir)[0].t
        # start_delay_s is 0.1: T = 0.05 s waits 0.1 s, T = 0.3 s waits a whole period.
        assert manifest["start_wait_s"] == max(0.1, manifest["cadence_s"])
        # The sampler starts before the engine and its warm-up, so this is a lower bound.
        assert first - sampler_start >= manifest["start_wait_s"]


# The sweep's own [harness] keys; everything else must match the Stack A cells.
SWEEP_ONLY_HARNESS_KEYS = {
    "runs_dir",  # the same today, but a sweep may go to its own directory
    "memory_clock_interval_s",  # the sweep reads the memory clock; stack_a leaves it off (#8)
}


def test_the_sweep_config_matches_stack_a_apart_from_its_cells():
    sweep = tomllib.loads((REPO / "configs/period_sweep.toml").read_text())
    stack_a = tomllib.loads((REPO / "configs/stack_a.toml").read_text())
    assert set(sweep) == set(stack_a)
    for section in set(sweep) - {"cells", "harness"}:
        assert sweep[section] == stack_a[section], section

    def shared(harness: dict) -> dict:
        return {k: v for k, v in harness.items() if k not in SWEEP_ONLY_HARNESS_KEYS}

    assert shared(sweep["harness"]) == shared(stack_a["harness"])
