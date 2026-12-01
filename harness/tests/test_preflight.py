"""Issue #11: the controller measures GPU load before it starts anything.

A fake `nvidia-smi` on PATH streams a fixed load, so these run without a GPU.
"""

import json
import os
import sys
from pathlib import Path

import pytest

from harness import config as config_module
from harness import controller
from harness.preflight import GpuBusy, check_gpu_load

FAKE_NVIDIA_SMI = """\
#!/bin/sh
# Streams $FAKE_GPU_LOAD for the load query; answers the other queries harmlessly.
case "$*" in
  *-lms=*) while true; do echo "$FAKE_GPU_LOAD"; sleep 0.05; done ;;
  *--query-compute-apps*) ;;
  *) echo "fake nvidia-smi" ;;
esac
"""

CONFIG = """
[harness]
runs_dir = "{runs}"
warmup_frames = 1
start_delay_s = 0.1
gpu_load_limit_pct = 10.0
preflight_window_s = 0.5
[model]
name = "dummy"
quant = "n/a"
prompt = "unused"
max_tokens = 1
labels = ["keep"]
[dummy]
low_s = 0.01
high_s = 0.02
[tiles]
synthetic_count = 2
image_size = 8
[[cells]]
id = "c"
cadence_s = 0.1
frames = 3
"""


@pytest.fixture
def fake_gpu(tmp_path, monkeypatch):
    """Put a fake nvidia-smi first on PATH; returns a setter for the load it reports."""
    if sys.platform == "win32":
        pytest.skip("the fake nvidia-smi is a shell script")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "nvidia-smi"
    script.write_text(FAKE_NVIDIA_SMI)
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return lambda load: monkeypatch.setenv("FAKE_GPU_LOAD", load)


@pytest.fixture
def events(monkeypatch):
    """Log, in order, when the preflight finishes and when the other tenants start."""
    log: list[str] = []
    real_check = controller.check_gpu_load

    def check(*args):
        result = real_check(*args)
        log.append("preflight")
        return result

    class CoRunner:  # stands in for harness.tenancy.Tenants: a planned co-runner
        def __init__(self, *args):
            pass

        def __enter__(self):
            log.append("co-runner start")
            return self

        def __exit__(self, *exc):
            log.append("co-runner stop")

        def describe(self):
            return {}

        def tenant0_env(self):
            return {}

    monkeypatch.setattr(controller, "check_gpu_load", check)
    monkeypatch.setattr(controller, "Tenants", CoRunner)
    return log


def run(tmp_path: Path) -> tuple[Path, BaseException | None]:
    path = tmp_path / "c.toml"
    path.write_text(CONFIG.format(runs=tmp_path / "runs"))
    config = config_module.load(path)
    error = None
    try:
        controller.run_cell(config, config.cell("c"), "dummy", stop_at=None, model_hash=None)
    except GpuBusy as exc:
        error = exc
    (cell_dir,) = (tmp_path / "runs").iterdir()
    return cell_dir, error


def test_load_at_the_limit_starts_the_run_after_the_check(tmp_path, fake_gpu, events):
    fake_gpu("10")  # at the limit is allowed
    cell_dir, error = run(tmp_path)

    assert error is None
    assert events == ["preflight", "co-runner start", "co-runner stop"]
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    preflight = manifest["preflight"]
    assert preflight["verdict"] == "pass" and preflight["gpu_load_limit_pct"] == 10.0
    assert len(preflight["samples"]) >= 3
    assert {s["gpu_util_pct"] for s in preflight["samples"]} == {"10"}
    assert manifest["frames_served"] == 3
    # Every preflight sample was taken before the first frame was sent.
    first_send = min(json.loads(line)["t_send"] for line in open(cell_dir / "records.jsonl"))
    assert max(s["t"] for s in preflight["samples"]) < first_send


def test_load_over_the_limit_stops_before_the_first_frame(tmp_path, fake_gpu, events):
    fake_gpu("37")
    cell_dir, error = run(tmp_path)

    assert isinstance(error, GpuBusy)
    assert "37%" in str(error) and "limit 10%" in str(error)
    assert events == ["preflight"]  # the co-runner never started
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    assert manifest["preflight"]["verdict"] == "fail"
    assert {s["gpu_util_pct"] for s in manifest["preflight"]["samples"]} == {"37"}
    assert manifest["frames_emitted"] == 0
    assert (cell_dir / "records.jsonl").read_text() == ""


def test_main_exits_with_the_load_and_the_limit(tmp_path, fake_gpu, events, monkeypatch):
    fake_gpu("37")
    path = tmp_path / "c.toml"
    path.write_text(CONFIG.format(runs=tmp_path / "runs"))
    monkeypatch.setattr(sys, "argv", ["controller", str(path), "--engine", "dummy"])
    with pytest.raises(SystemExit, match=r"before c's first frame: GPU load peak 37%.*limit 10%"):
        controller.main()


def test_unreadable_load_fails(fake_gpu):
    fake_gpu("[N/A]")
    preflight = check_gpu_load(limit_pct=10.0, window_s=0.3)
    assert preflight.verdict == "fail" and "unreadable" in preflight.message()


def test_no_nvidia_smi_is_unmeasured_not_a_failure(monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    preflight = check_gpu_load(limit_pct=10.0, window_s=5.0)
    assert preflight.verdict == "unmeasured" and preflight.samples == []


def test_limit_out_of_range_is_refused(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(CONFIG.format(runs="runs").replace("= 10.0", "= 150.0"))
    with pytest.raises(ValueError, match="gpu_load_limit_pct"):
        config_module.load(path)
