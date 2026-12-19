"""Issue #11: the controller measures GPU load before it starts anything.

A fake `nvidia-smi` on PATH streams whatever load the test writes to a file,
so these run without a GPU.
"""

import csv
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from harness import config as config_module
from harness import controller, preflight, serving
from harness.preflight import GpuBusy, PreflightFailed, check_gpu_load, wait_for_quiet_gpu

FAKE_NVIDIA_SMI = """\
#!/bin/sh
# Streams the load in $FAKE_GPU_LOAD_FILE (re-read every line); answers other queries harmlessly.
case "$*" in
  *-lms=*) while true; do cat "$FAKE_GPU_LOAD_FILE"; sleep 0.05; done ;;
  *--query-compute-apps*) ;;
  *) echo "fake nvidia-smi" ;;
esac
"""

CELL = """
[[cells]]
id = "{id}"
cadence_s = 0.1
frames = 3
"""

CONFIG = """
[harness]
runs_dir = "{runs}"
warmup_frames = 1
start_delay_s = 0.1
gpu_load_limit_pct = 10.0
preflight_window_s = 0.3
preflight_wait_s = {wait}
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
"""


@pytest.fixture(autouse=True)
def short_pause(monkeypatch):
    monkeypatch.setattr(preflight, "RETRY_PAUSE_S", 0.05)


@pytest.fixture
def gpu_load(tmp_path, monkeypatch):
    """Put a fake nvidia-smi first on PATH; returns a setter for the load it reports."""
    if sys.platform == "win32":
        pytest.skip("the fake nvidia-smi is a shell script")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "nvidia-smi"
    script.write_text(FAKE_NVIDIA_SMI)
    script.chmod(0o755)
    load_file = tmp_path / "gpu_load"
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_GPU_LOAD_FILE", str(load_file))
    return lambda load: load_file.write_text(f"{load}\n")


@pytest.fixture
def no_nvidia_smi(monkeypatch):
    """Hide nvidia-smi from the preflight only (git and the rest stay on PATH)."""
    monkeypatch.setattr(preflight, "shutil", SimpleNamespace(which=lambda name: None))


@pytest.fixture
def events(monkeypatch):
    """Log, in order, each preflight attempt and when the other tenants start and stop."""
    log: list[str] = []
    real_check = preflight.check_gpu_load

    def check(*args, **kwargs):
        attempt = real_check(*args, **kwargs)
        log.append(f"preflight {attempt.verdict}")
        return attempt

    class CoRunner:  # stands in for harness.tenancy.Tenants: a planned co-runner
        def __init__(self, config, cell, cell_dir):
            self.cell = cell

        def __enter__(self):
            log.append(f"{self.cell.id} co-runner start")
            return self

        def __exit__(self, *exc):
            log.append(f"{self.cell.id} co-runner stop")

        def describe(self):
            return {}

        def tenant0_env(self):
            return {}

    monkeypatch.setattr(preflight, "check_gpu_load", check)
    monkeypatch.setattr(controller, "Tenants", CoRunner)
    return log


def write_config(tmp_path: Path, wait_s: float = 0, cells=("c",)) -> Path:
    path = tmp_path / "c.toml"
    text = CONFIG.format(runs=tmp_path / "runs", wait=wait_s)
    path.write_text(text + "".join(CELL.format(id=cell_id) for cell_id in cells))
    return path


def manifest_of(tmp_path: Path, cell_id: str) -> dict:
    (cell_dir,) = (tmp_path / "runs").glob(f"{cell_id}-*")
    return json.loads((cell_dir / "manifest.json").read_text())


def run(tmp_path: Path, engine: str = "dummy", wait_s: float = 0) -> BaseException | None:
    config = config_module.load(write_config(tmp_path, wait_s))
    try:
        controller.run_cell(
            config, config.cell("c"), serving.select(config, engine), stop_at=None, model_hash=None
        )
    except (GpuBusy, PreflightFailed) as exc:
        return exc
    return None


def run_main(tmp_path, monkeypatch, *args: str, wait_s: float = 0, cells=("c",)) -> None:
    path = write_config(tmp_path, wait_s, cells)
    monkeypatch.setattr(sys, "argv", ["controller", str(path), *args])
    controller.main()


def verdicts(manifest: dict) -> list[str]:
    return [a["verdict"] for a in manifest["preflight"]["attempts"]]


def preflight_samples(tmp_path: Path, cell_id: str) -> dict[int, list[dict]]:
    """The cell's preflight.csv, grouped by attempt (1, 2, ...)."""
    (cell_dir,) = (tmp_path / "runs").glob(f"{cell_id}-*")
    by_attempt: dict[int, list[dict]] = {}
    with open(cell_dir / "preflight.csv", newline="") as f:
        for row in csv.DictReader(f):
            by_attempt.setdefault(int(row["attempt"]), []).append(row)
    return by_attempt


def test_load_at_the_limit_starts_the_run_after_the_check(tmp_path, gpu_load, events):
    gpu_load(10)  # at the limit is allowed
    assert run(tmp_path) is None

    assert events == ["preflight pass", "c co-runner start", "c co-runner stop"]
    manifest = manifest_of(tmp_path, "c")
    assert manifest["preflight"]["gpu_load_limit_pct"] == 10.0
    assert "skipped" not in manifest
    assert manifest["preflight"]["attempts"] == [{"attempt": 1, "verdict": "pass"}]
    (samples,) = preflight_samples(tmp_path, "c").values()  # the raw samples: CSV, not manifest
    assert len(samples) >= 3 and {s["gpu_util_pct"] for s in samples} == {"10"}
    assert manifest["frames_served"] == 3
    # Every preflight sample was taken before the first frame was sent.
    (cell_dir,) = (tmp_path / "runs").iterdir()
    first_send = min(json.loads(line)["t_send"] for line in open(cell_dir / "records.jsonl"))
    assert max(float(s["t"]) for s in samples) < first_send


def test_load_over_the_limit_skips_the_cell_before_the_first_frame(tmp_path, gpu_load, events):
    gpu_load(37)
    error = run(tmp_path)  # preflight_wait_s = 0: one attempt, no wait

    assert isinstance(error, GpuBusy)
    assert "37%" in str(error) and "limit 10%" in str(error)
    assert events == ["preflight busy"]  # the co-runner never started
    manifest = manifest_of(tmp_path, "c")
    assert manifest["skipped"] == "gpu_busy" and "aborted" not in manifest
    assert verdicts(manifest) == ["busy"]
    assert manifest["frames_emitted"] == 0


def test_observed_contention_keeps_busy_evidence_and_runs(tmp_path, gpu_load, events):
    gpu_load(37)
    config = config_module.load(write_config(tmp_path, wait_s=600))
    controller.run_cell(
        config,
        config.cell("c"),
        serving.select(config, "dummy"),
        None,
        None,
        observed_contention=True,
    )
    manifest = manifest_of(tmp_path, "c")
    assert verdicts(manifest) == ["busy"]
    assert manifest["preflight"]["wait_s"] == 0
    assert manifest["measurement_scope"] == "observed-contention"
    assert manifest["performance_eligible"] and manifest["complete"]
    assert manifest["frames_served"] == 3 and "skipped" not in manifest


def test_observed_contention_still_rejects_unreadable_measurements(tmp_path, gpu_load, events):
    gpu_load("[N/A]")
    config = config_module.load(write_config(tmp_path))
    with pytest.raises(PreflightFailed, match="unreadable"):
        controller.run_cell(
            config,
            config.cell("c"),
            serving.select(config, "dummy"),
            None,
            None,
            observed_contention=True,
        )
    assert manifest_of(tmp_path, "c")["frames_emitted"] == 0


def test_functional_and_observed_contention_are_distinct_scopes(tmp_path):
    config = config_module.load(write_config(tmp_path))
    with pytest.raises(ValueError, match="separate measurement scopes"):
        controller.run_cell(
            config,
            config.cell("c"),
            serving.select(config, "dummy"),
            None,
            None,
            functional=True,
            observed_contention=True,
        )
    assert not (tmp_path / "runs").exists()


def test_busy_then_quiet_within_the_wait_runs_the_cell(tmp_path, gpu_load, events, monkeypatch):
    gpu_load(60)
    real_check = preflight.check_gpu_load

    def labmate_job_ends_after_one_attempt(*args, **kwargs):
        attempt = real_check(*args, **kwargs)
        gpu_load(5)
        return attempt

    monkeypatch.setattr(preflight, "check_gpu_load", labmate_job_ends_after_one_attempt)
    assert run(tmp_path, wait_s=30) is None

    assert events == ["preflight busy", "preflight pass", "c co-runner start", "c co-runner stop"]
    manifest = manifest_of(tmp_path, "c")
    assert verdicts(manifest) == ["busy", "pass"]
    samples = preflight_samples(tmp_path, "c")
    assert {s["gpu_util_pct"] for s in samples[1]} == {"60"}
    assert {s["gpu_util_pct"] for s in samples[2]} == {"5"}
    assert manifest["frames_served"] == 3


def test_busy_for_the_whole_wait_skips_the_cell_and_runs_the_next(
    tmp_path, gpu_load, events, monkeypatch, capsys
):
    gpu_load(60)
    real_run_cell = controller.run_cell

    def labmate_job_ends_before_the_second_cell(config, cell, *args, **kwargs):
        if cell.id == "second":
            gpu_load(5)
        return real_run_cell(config, cell, *args, **kwargs)

    monkeypatch.setattr(controller, "run_cell", labmate_job_ends_before_the_second_cell)
    with pytest.raises(SystemExit) as exit_info:
        run_main(tmp_path, monkeypatch, "--engine", "dummy", wait_s=1, cells=("first", "second"))

    assert exit_info.value.code == controller.EXIT_SKIPPED == 3  # finished, with a skip
    message = capsys.readouterr().err
    assert "1 cell(s) skipped" in message and "first: GPU busy: GPU load peak 60%" in message
    assert "limit 10%" in message and "gave up after preflight_wait_s = 1 s" in message
    first = manifest_of(tmp_path, "first")
    assert first["skipped"] == "gpu_busy" and first["frames_emitted"] == 0
    assert len(verdicts(first)) >= 2 and set(verdicts(first)) == {"busy"}
    assert first["preflight"]["stopped_waiting"] == "wait_s"
    assert "first co-runner start" not in events
    second = manifest_of(tmp_path, "second")
    assert verdicts(second) == ["pass"] and second["frames_served"] == 3
    assert events[-2:] == ["second co-runner start", "second co-runner stop"]


def test_max_minutes_cuts_the_wait_short(gpu_load):
    gpu_load(60)
    started = time.monotonic()
    result = wait_for_quiet_gpu(
        limit_pct=10.0,
        window_s=0.3,
        wait_s=600,
        allow_unmeasured=False,
        run_s=60,  # the cell needs a minute after the check, and only 5 s are left
        stop_at=started + 5,
    )
    assert result.verdict == "busy" and len(result.attempts) == 1
    assert result.stopped_waiting == "max_minutes"
    assert time.monotonic() - started < 2
    assert "--max-minutes" in result.message()


def test_no_nvidia_smi_with_the_dummy_engine_runs_unmeasured(tmp_path, no_nvidia_smi, events):
    assert run(tmp_path, engine="dummy") is None

    assert events == ["preflight unmeasured", "c co-runner start", "c co-runner stop"]
    manifest = manifest_of(tmp_path, "c")
    assert manifest["preflight"]["attempts"] == [{"attempt": 1, "verdict": "unmeasured"}]
    assert preflight_samples(tmp_path, "c") == {}  # header only
    assert manifest["frames_served"] == 3


def test_no_nvidia_smi_with_a_real_engine_stops_the_whole_run_at_once(
    tmp_path, no_nvidia_smi, events, monkeypatch
):
    # The preflight runs before the engine is built, so the config needs no [llama_server].
    # model_hash is only read when [llama_server] exists, so --engine llama gets this far.
    # The run ends with a message and exit status 1, not a traceback.
    with pytest.raises(
        SystemExit,
        match="stopped before the first frame of first: .*nvidia-smi not found.*limit 10%",
    ):
        run_main(tmp_path, monkeypatch, "--engine", "llama", wait_s=30, cells=("first", "second"))

    assert events == ["preflight no nvidia-smi"]  # no wait, no retry, no second cell
    first = manifest_of(tmp_path, "first")
    assert "skipped" not in first and "PreflightFailed" in first["aborted"]
    assert first["frames_emitted"] == 0
    assert not list((tmp_path / "runs").glob("second-*"))


def test_unreadable_load_stops_the_run(gpu_load):
    gpu_load("[N/A]")
    attempt = check_gpu_load(limit_pct=10.0, window_s=0.3, allow_unmeasured=True)
    assert attempt.verdict == "unreadable"
    result = wait_for_quiet_gpu(10.0, 0.3, 30, True, run_s=1, stop_at=None)
    assert len(result.attempts) == 1  # not retried: it is not a busy GPU
    with pytest.raises(PreflightFailed, match="unreadable"):
        preflight.require(result)


def test_limit_out_of_range_is_refused(tmp_path):
    path = write_config(tmp_path)
    path.write_text(path.read_text().replace("= 10.0", "= 150.0"))
    with pytest.raises(ValueError, match="gpu_load_limit_pct"):
        config_module.load(path)


def test_a_cell_with_no_time_left_is_a_skip_too(tmp_path, gpu_load, monkeypatch, capsys):
    gpu_load(0)
    monkeypatch.setattr(controller, "ENGINE_START_ALLOWANCE_S", 3600)  # never fits in a minute
    with pytest.raises(SystemExit) as exit_info:
        run_main(tmp_path, monkeypatch, "--engine", "dummy", "--max-minutes", "1")
    assert exit_info.value.code == controller.EXIT_SKIPPED
    assert "c: would exceed --max-minutes" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()  # nothing started, no cell directory


def test_every_cell_run_exits_0(tmp_path, gpu_load, events, monkeypatch):
    gpu_load(0)
    run_main(tmp_path, monkeypatch, "--engine", "dummy", cells=("a", "b"))  # no SystemExit
    assert [verdicts(manifest_of(tmp_path, c)) for c in ("a", "b")] == [["pass"], ["pass"]]
