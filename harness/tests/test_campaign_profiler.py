import importlib.util
import shutil
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "campaign_profiler", Path(__file__).resolve().parents[2] / "setup/campaign_nsys_root.py"
)
profiler = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(profiler)


def launch(path, session="four123r71"):
    return [
        "launch",
        "--session-new=" + session,
        "--trace=cuda-sw,nvtx,osrt",
        profiler.PYTHON,
        "-u",
        str(profiler.REPO / "scripts/campaign_row.py"),
        str(path),
    ]


def test_only_fixed_unprivileged_workload_is_launched():
    path = profiler.ROOT / "attempts/071-99/job.json"
    cmd, directory, name = profiler.build(launch(path))
    assert "--run-as=pulak" in cmd
    assert directory == path.parent and name == "four123r71"
    assert cmd[-1] == str(path)


def test_installed_workload_path_resolves_mps_gpu_query():
    if not Path("/usr/sbin/nvidia-smi").exists():
        pytest.skip("Requires the Thor NVIDIA utility installation")
    cmd, _, _ = profiler.build(launch(profiler.ROOT / "attempts/071-99/job.json"))
    setting = next(value for value in cmd if value.startswith("--env-var="))
    env = dict(value.split("=", 1) for value in setting.split("=", 1)[1].split(","))
    binary = shutil.which("nvidia-smi", path=env["PATH"])
    assert binary and Path(binary).resolve() == Path("/usr/sbin/nvidia-smi").resolve()


@pytest.mark.parametrize(
    "change",
    [
        lambda args: args + ["--run-as=root"],
        lambda args: args[:3] + ["/bin/bash"] + args[4:],
        lambda args: launch("/tmp/job.json"),
        lambda args: launch(profiler.ROOT / "attempts/001-99/job.json"),
        lambda args: launch(profiler.ROOT / "attempts/071-99/job.json", "otheruser"),
        lambda args: launch(profiler.ROOT / "attempts/072-99/job.json"),
    ],
)
def test_rejects_privilege_and_path_changes(change):
    with pytest.raises(ValueError):
        profiler.build(change(launch(profiler.ROOT / "attempts/071-99/job.json")))


def test_start_requires_all_planned_counters():
    args = [
        "start",
        "--session=four123r71",
        "--output=" + str(profiler.ROOT / "attempts/071-99/profile"),
        "--sample=none",
        "--cpuctxsw=process-tree",
        "--gpuctxsw=true",
        "--gpu-metrics-devices=all",
        "--soc-metrics=true",
    ]
    assert profiler.build(args)[0] == [profiler.NSYS, *args]
    with pytest.raises(ValueError):
        profiler.build(args[:-1])


def test_rejects_symlinked_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(profiler, "ROOT", tmp_path)
    (tmp_path / "attempts").mkdir()
    (tmp_path / "attempts/071-99").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError):
        profiler.build(launch(tmp_path / "attempts/071-99/job.json"))
