import json
import os
from dataclasses import replace

import pytest

from harness import config
from harness.co_runner import CoRunner
from harness.tests.test_config import MINIMAL


def fake_binary(tmp_path, *, ready=True, ignore_stop=False, fail=False):
    binary = tmp_path / "load"
    binary.write_text(
        "#!/usr/bin/env python3\n"
        "import json,os,signal,sys,time\n"
        "from pathlib import Path\n"
        "options=dict(zip(sys.argv[1::2],sys.argv[2::2]))\n"
        "running=True\n"
        "def stop(*args):\n global running\n running=False\n"
        f"signal.signal(signal.SIGTERM, {'signal.SIG_IGN' if ignore_stop else 'stop'})\n"
        + ("sys.exit(3)\n" if fail else "")
        + "start=time.monotonic_ns()\n"
        + (
            "Path(options['--ready']).write_text(json.dumps(dict(pid=os.getpid(),"
            "mode=options['--mode'],ready_ns=start,clock='CLOCK_MONOTONIC')))\n"
            if ready else ""
        )
        + "while running: time.sleep(.005)\n"
        + "row=dict(iteration=0,start_ns=start,end_ns=time.monotonic_ns(),gpu_ms=1)\n"
        + "print(json.dumps(row))\n"
    )
    binary.chmod(0o755)
    return binary


def cell(binary):
    return config.CellConfig(
        id="load", cadence_s=1, frames=2, co_runner="compute", co_runner_bin=str(binary)
    )


@pytest.mark.parametrize("failure", [None, RuntimeError("engine failed"), KeyboardInterrupt()])
def test_cleanup_after_success_failure_and_interruption(tmp_path, failure):
    runner = CoRunner(cell(fake_binary(tmp_path)), tmp_path)
    try:
        with runner:
            assert runner.info["ready"]["pid"] == runner.process.pid
            assert runner.process.poll() is None
            if failure:
                raise failure
    except BaseException as caught:
        assert caught is failure
    assert runner.info["stopped"] and runner.info["iterations"] == 1
    with pytest.raises(ProcessLookupError):
        os.kill(runner.process.pid, 0)
    assert json.loads((tmp_path / "co-runner.jsonl").read_text())["iteration"] == 0


def test_readiness_timeout_stops_only_owned_process(tmp_path):
    runner = CoRunner(cell(fake_binary(tmp_path, ready=False)), tmp_path, ready_timeout_s=0.1)
    with pytest.raises(TimeoutError):
        with runner:
            pytest.fail("not ready")
    assert runner.process.poll() == 0 and runner.info["stopped"]


def test_early_failure_refuses_start(tmp_path):
    runner = CoRunner(cell(fake_binary(tmp_path, fail=True)), tmp_path)
    with pytest.raises(RuntimeError, match="before readiness"):
        with runner:
            pytest.fail("not ready")
    assert runner.process.returncode == 3


def test_forced_cleanup_is_visible_and_not_a_success(tmp_path):
    runner = CoRunner(cell(fake_binary(tmp_path, ignore_stop=True)), tmp_path, stop_timeout_s=0.05)
    with pytest.raises(RuntimeError, match="failed"):
        with runner:
            pass
    assert runner.info["forced_cleanup"] and runner.info["stopped"]


def test_exited_load_invalidates_run(tmp_path):
    runner = CoRunner(cell(fake_binary(tmp_path)), tmp_path)
    with pytest.raises(RuntimeError, match="failed"):
        with runner:
            runner.process.terminate()
            runner.process.wait(timeout=5)
    assert runner.info["exited_early"]


def test_stale_readiness_is_rejected_without_launch(tmp_path):
    (tmp_path / "co-runner-ready.json").write_text("{}")
    runner = CoRunner(cell(fake_binary(tmp_path)), tmp_path)
    with pytest.raises(RuntimeError, match="stale"):
        with runner:
            pass
    assert runner.process is None


def test_none_does_not_launch_or_open_a_log(tmp_path):
    runner = CoRunner(replace(cell("unused"), co_runner="none"), tmp_path)
    with runner:
        pass
    assert runner.process is None and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "setting",
    ['co_runner_size = 0', 'co_runner_memory_mib = 0', 'co_runner_batch = 0',
     'co_runner_pause_ms = nan', 'co_runner_pause_ms = -1'],
)
def test_invalid_load_settings_are_refused(tmp_path, setting):
    path = tmp_path / "bad.toml"
    path.write_text(MINIMAL + 'co_runner = "compute"\nco_runner_bin = "/not/run"\n' + setting)
    with pytest.raises(ValueError, match="load settings"):
        config.load(path)


def test_resource_load_requires_binary(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text(MINIMAL + 'co_runner = "memory"\n')
    with pytest.raises(ValueError, match="co_runner_bin"):
        config.load(path)


@pytest.mark.parametrize("failure", [None, RuntimeError("model failed"), KeyboardInterrupt()])
def test_controller_records_load_identity_and_cleanup(tmp_path, monkeypatch, failure):
    from harness import controller, serving

    binary = fake_binary(tmp_path)
    path = tmp_path / "cell.toml"
    path.write_text(f'''[harness]
runs_dir = "{tmp_path / "runs"}"
monitors = []
warmup_frames = 0
start_delay_s = 0
[model]
name = "dummy"
quant = "none"
prompt = "unused"
max_tokens = 1
labels = ["keep"]
[tiles]
synthetic_count = 1
image_size = 8
[dummy]
low_s = 0.001
high_s = 0.001
[[cells]]
id = "resource-load"
cadence_s = 0.01
frames = 1
co_runner = "memory"
co_runner_bin = "{binary}"
''')
    loaded = config.load(path)
    monkeypatch.setattr(controller, "device_snapshot", lambda: {})
    monkeypatch.setattr(controller, "power_mode", lambda: "120W")
    if failure is not None:

        async def fail(*args, **kwargs):
            raise failure

        monkeypatch.setattr(controller, "measure", fail)
    try:
        controller.run_cell(
            loaded, loaded.cell("resource-load"), serving.select(loaded, "dummy"),
            None, None, functional=True,
        )
    except BaseException as caught:
        assert caught is failure
    (directory,) = (tmp_path / "runs").iterdir()
    manifest = json.loads((directory / "manifest.json").read_text())
    load = manifest["resource_co_runner"]
    assert load["mode"] == "memory" and load["stopped"] and load["iterations"] == 1
    assert load["ready"]["pid"] == load["pid"]
    assert manifest["complete"] is (failure is None)
