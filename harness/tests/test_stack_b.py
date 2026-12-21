"""Issue #6: Stack B (a robot policy) runs through the controller, configured by TOML.

A fake policy stands in for LeRobot, so these run without torch or a GPU.
"""

import asyncio
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from harness import config as config_module
from harness import controller, serving
from harness.engines import lerobot as lerobot_engine
from harness.engines.lerobot import LeRobotClient, LeRobotEngine
from harness.feeder import run_mailbox
from harness.records import RequestRecord, read_records

CONFIGS = Path(__file__).parents[2] / "configs"

CAMERAS = {"observation.images.top": (3, 8, 8), "observation.images.wrist": (3, 4, 4)}

CONFIG = """
stack = "B"
[harness]
runs_dir = "{runs}"
warmup_frames = 2
start_delay_s = 0.1
preflight_window_s = 0.3
[policies.fake]
type = "fake"
checkpoint = "fake/checkpoint"
state_dim = 7
[policies.fake.cameras]
"observation.images.top" = [3, 8, 8]
"observation.images.wrist" = [3, 4, 4]
[observations]
pool_size = 4
first_seed = 10
task = "pick up the cube"
[dummy]
kind = "constant"
low_s = 0.01
high_s = 0.01
[[cells]]
id = "c"
policy = "fake"
cadence_s = {cadence}
frames = {frames}
"""


@dataclass
class FakeChunk:  # what harness.engines.lerobot_policy.LeRobotPolicy.act returns
    t_ready: float
    n_actions: int
    stages_ms: dict[str, float]


class FakePolicy:
    """Sleeps `service_s` per call; fails the calls whose (0-based) number is in `fail_on`."""

    def __init__(self, service_s: float, fail_on: tuple[int, ...] = (), state_dim: int = 7):
        self.service_s = service_s
        self.fail_on = fail_on
        self._state_dim = state_dim
        self.calls: list[tuple[dict, str]] = []

    def camera_shapes(self):
        return CAMERAS

    def state_dim(self) -> int:
        return self._state_dim

    def weight_dtype(self) -> str:
        return "bfloat16"

    def act(self, observation: dict, task: str) -> FakeChunk:
        call = len(self.calls)
        self.calls.append((observation, task))
        time.sleep(self.service_s)
        if call in self.fail_on:
            raise RuntimeError("fake policy failed")
        return FakeChunk(time.monotonic(), 50, {"inference": self.service_s * 1000})


QUIET_NVIDIA_SMI = """\
#!/bin/sh
# A quiet GPU: 0% load on every line; no compute apps.
case "$*" in
  *-lms=*) while true; do echo 0; sleep 0.05; done ;;
  *--query-compute-apps*) ;;
  *) echo "fake nvidia-smi" ;;
esac
"""


@pytest.fixture(autouse=True)
def quiet_gpu(tmp_path, monkeypatch):
    """A fake nvidia-smi first on PATH, so the preflight passes without a GPU."""
    if sys.platform == "win32":
        pytest.skip("the fake nvidia-smi is a shell script")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "nvidia-smi"
    script.write_text(QUIET_NVIDIA_SMI)
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def write_config(tmp_path: Path, cadence_s: float = 0.1, frames: int = 20) -> Path:
    path = tmp_path / "b.toml"
    path.write_text(CONFIG.format(runs=tmp_path / "runs", cadence=cadence_s, frames=frames))
    return path


def use_fake_policy(monkeypatch, policy: FakePolicy) -> None:
    """Make the controller's lerobot engine load `policy` instead of LeRobot."""

    monkeypatch.setattr(lerobot_engine, "load_policy", lambda _: (policy, "0.0.0-fake"))


def run_cell(tmp_path: Path, engine: str, **config) -> Path:
    loaded = config_module.load(write_config(tmp_path, **config))
    selection = serving.select(loaded, engine)
    return controller.run_cell(loaded, loaded.cell("c"), selection, stop_at=None, model_hash=None)


# --- the config -------------------------------------------------------------------------


def test_shipped_stack_b_config_says_policy_inputs_release_and_deadline():
    loaded = config_module.load(CONFIGS / "stack_b.toml")
    assert loaded.stack == "B" and loaded.model is None
    assert set(loaded.policies) == {"smolvla", "pi05"}
    smolvla = loaded.policies["smolvla"]
    assert smolvla.checkpoint == "lerobot/smolvla_base" and smolvla.state_dim == 6
    assert set(smolvla.cameras.values()) == {(3, 256, 256)}
    assert loaded.observations.task and loaded.observations.source == "synthetic"
    repeat = loaded.cell("smolvla-T1-repeat")  # issue #6, step 4: 1 Hz, 20 requests
    assert (repeat.policy, repeat.cadence_s, repeat.frames) == ("smolvla", 1.0, 20)
    assert repeat.deadline_after_s == 1.0  # no deadline_s: one frame period
    assert loaded.harness.warmup_frames == 3  # as the saved run_b1.py run


def test_shipped_stack_a_configs_are_still_stack_a():
    for name in ("stack_a.toml", "gate1.toml", "space_multitenancy.toml"):
        loaded = config_module.load(CONFIGS / name)
        assert loaded.stack == "A" and loaded.policies == {} and loaded.observations is None


def test_deadline_can_differ_from_the_period(tmp_path):
    path = write_config(tmp_path)
    path.write_text(path.read_text() + "deadline_s = 0.25\n")
    cell = config_module.load(path).cell("c")
    assert (cell.cadence_s, cell.deadline_after_s) == (0.1, 0.25)


@pytest.mark.parametrize(
    "edit,error,match",
    [
        (lambda t: t.replace('policy = "fake"', 'policy = "other"'), ValueError, "policy must"),
        (lambda t: t.replace("[observations]", "[unused]"), ValueError, "observations"),
        (lambda t: t.replace('stack = "B"', 'stack = "C"'), ValueError, "stack must"),
        (lambda t: t + "tenants = 2\nload = 'steady'\n", NotImplementedError, "runs alone"),
        (lambda t: t + "deadline_s = 0\n", ValueError, "deadline_s"),
        (lambda t: t.replace("pool_size = 4", 'source = "libero"'), NotImplementedError, "source"),
        (lambda t: t.replace("[3, 4, 4]", "[4, 4]"), ValueError, "channels, height, width"),
    ],
)
def test_bad_stack_b_configs_are_refused(tmp_path, edit, error, match):
    path = write_config(tmp_path)
    path.write_text(edit(path.read_text()))
    with pytest.raises(error, match=match):
        config_module.load(path)


def test_a_stack_a_cell_cannot_name_a_policy(tmp_path):
    text = (CONFIGS / "gate1.toml").read_text() + 'policy = "smolvla"\n'
    path = tmp_path / "a.toml"
    path.write_text(text)
    with pytest.raises(ValueError, match="Stack B"):
        config_module.load(path)


@pytest.mark.parametrize(
    "config_name,engine", [("stack_b.toml", "llama"), ("gate1.toml", "lerobot")]
)
def test_an_engine_of_the_other_stack_is_refused_before_any_cell(monkeypatch, config_name, engine):
    monkeypatch.setattr(sys, "argv", ["controller", str(CONFIGS / config_name), "--engine", engine])
    with pytest.raises(SystemExit) as exit_info:
        controller.main()
    assert "does not serve a Stack" in str(exit_info.value.code)


@pytest.mark.parametrize(
    "config_name,engine", [("stack_b.toml", "lerobot"), ("gate1.toml", "llama")]
)
def test_each_stack_has_its_own_default_engine_and_client(config_name, engine):
    selection = serving.select(config_module.load(CONFIGS / config_name))
    assert selection.engine == engine
    assert selection.client == serving.ENGINES[engine].default_client


# --- the engine -------------------------------------------------------------------------


def policy_settings(**overrides) -> config_module.PolicyConfig:
    fields = {"name": "fake", "type": "fake", "checkpoint": "fake/checkpoint"}
    return config_module.PolicyConfig(**(fields | overrides))


def test_engine_refuses_a_policy_whose_inputs_differ_from_the_config():
    policy = FakePolicy(0.0, state_dim=9)
    engine = LeRobotEngine(policy_settings(state_dim=7), load=lambda _: (policy, "v"))
    with pytest.raises(ValueError, match="state_dim: config says 7, policy takes 9"):
        engine.__enter__()


def test_client_replies_with_the_chunk_and_the_engine_stage_times():
    policy = FakePolicy(0.01)
    client = LeRobotClient()
    with LeRobotEngine(policy_settings(), load=lambda _: (policy, "v")) as engine:

        async def one():
            async with client.session(engine.endpoint) as send:
                return await send(client.prepare_observation({"observation.state": 0}, "the task"))

        reply = asyncio.run(one())
    assert reply.n_actions == 50 and reply.engine_stages_ms == {"inference": 10.0}
    assert reply.t_first_token is None and reply.t_last_token is not None
    assert policy.calls == [({"observation.state": 0}, "the task")]


def test_lerobot_is_imported_only_when_a_policy_loads():
    assert "lerobot" not in sys.modules and "torch" not in sys.modules
    assert lerobot_engine.load_policy  # the import that would need them is inside


def test_mailbox_deadline_is_scheduled_release_plus_deadline_s():
    async def serve(frame):
        return RequestRecord.overwritten(
            frame.frame_id,
            frame.t_obs,
            frame.deadline,
            None,
            t_scheduled=frame.t_scheduled,
            **{"engine": "e", "model": "m", "quant": "q", "power_mode": "p"},
        )

    run = asyncio.run(run_mailbox(serve, 0.02, 5, ["x"], {}, start_delay_s=0.01, deadline_s=0.5))
    assert [round(r.deadline - r.t_scheduled, 9) for r in run.records] == [0.5] * 5


# --- whole cells ------------------------------------------------------------------------


def test_slow_fake_policy_every_emitted_frame_is_served_overwritten_or_an_error(
    tmp_path, monkeypatch
):
    # 0.25 s per chunk against a frame every 0.1 s: most frames are overwritten.
    # Calls 0-1 are warm-up; call 4 (the third measured request) fails.
    policy = FakePolicy(0.25, fail_on=(4,))
    use_fake_policy(monkeypatch, policy)
    cell_dir = run_cell(tmp_path, "lerobot", cadence_s=0.1, frames=20)

    manifest = json.loads((cell_dir / "manifest.json").read_text())
    records = read_records(cell_dir / "records.jsonl")
    assert manifest["frames_emitted"] == 20 == len(records)
    assert manifest["frames_emitted"] == (
        manifest["frames_served"] + manifest["frames_overwritten"] + manifest["frames_error"]
    )
    assert manifest["frames_overwritten"] > 0 and manifest["frames_error"] == 1
    assert sorted(r.req_id for r in records) == list(range(20))  # each frame exactly once

    served = [r for r in records if r.outcome == "ok"]
    assert all(r.n_actions == 50 and r.engine_stages_ms == {"inference": 250.0} for r in served)
    assert {(r.engine, r.model, r.quant) for r in records} == {
        ("lerobot@0.0.0-f", "fake/checkpoint", "bfloat16")
    }
    assert all(r.missed for r in served)  # 0.25 s > the 0.1 s deadline
    assert all(task == "pick up the cube" for _, task in policy.calls)
    first = policy.calls[0][0]  # observations are shaped as the policy takes them
    assert {k: v.shape for k, v in first.items()} == {
        "observation.images.top": (8, 8, 3),
        "observation.images.wrist": (4, 4, 3),
        "observation.state": (7,),
    }


def test_stack_b_manifest_records_the_config_so_the_run_can_be_repeated(tmp_path, monkeypatch):
    use_fake_policy(monkeypatch, FakePolicy(0.01))
    cell_dir = run_cell(tmp_path, "lerobot", cadence_s=0.05, frames=3)

    manifest = json.loads((cell_dir / "manifest.json").read_text())
    config_path = tmp_path / "b.toml"
    assert manifest["stack"] == "B" and manifest["engine_kind"] == "lerobot"
    assert manifest["config_path"] == str(config_path)
    assert manifest["config_sha256"] == hashlib.sha256(config_path.read_bytes()).hexdigest()
    assert manifest["config_text"] == config_path.read_text()
    assert manifest["policy"]["checkpoint"] == "fake/checkpoint"
    assert manifest["observations"] == {
        "task": "pick up the cube",
        "source": "synthetic",
        "pool_size": 4,
        "first_seed": 10,
    }
    assert manifest["inputs"]["state_dim"] == 7
    assert manifest["inputs"]["lerobot_version"] == "0.0.0-fake"
    assert (manifest["cadence_s"], manifest["deadline_s"]) == (0.05, 0.05)
    assert manifest["quant"] == "bfloat16" and manifest["frames_served"] == 3
    for name in ("records.jsonl", "power.csv", "preflight.csv"):  # as a Stack A cell
        assert (cell_dir / name).exists()
    tile_ids = {r.tile_id for r in read_records(cell_dir / "records.jsonl")}
    assert tile_ids <= {f"synthetic-{seed}" for seed in range(10, 14)}


def test_stack_b_runs_with_the_dummy_engine_on_declared_shapes(tmp_path):
    cell_dir = run_cell(tmp_path, "dummy", cadence_s=0.05, frames=3)
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    assert manifest["frames_served"] == 3 and manifest["quant"] == "n/a"
    assert manifest["inputs"]["camera_shapes"]["observation.images.top"] == [3, 8, 8]


def test_action_cell_round_trip_through_collect_and_report(tmp_path):
    from harness import compare, report, results
    from harness.collect import collect

    path = write_config(tmp_path, cadence_s=0.1, frames=16)
    path.write_text(
        path.read_text().replace("cadence_s = 0.1", "control = {hz=50, chunk=8, refill=4, dim=7}")
    )
    cfg = config_module.load(path)
    assert cfg.cell("c").deadline_after_s is None
    directory = controller.run_cell(
        cfg, cfg.cell("c"), serving.select(cfg, "dummy"), stop_at=None, model_hash=None
    )
    records = read_records(directory / "records.jsonl")
    assert records[0].deadline is None
    assert records[1].control_tick == 4
    assert records[1].deadline - records[1].t_scheduled == pytest.approx(4 / 50)
    raw = report.report(directory)
    assert raw["complete"] and raw["control"]["ticks"] == 16
    assert raw["n_requests"] == len(records) - 1
    assert "miss_rate_at_cadence" not in raw
    out = tmp_path / "collected"
    collect([directory], out)
    loaded = results.load(out)
    assert loaded.records(directory.name) == records
    assert len(loaded.manifest(directory.name)["control_ticks"]) == 16
    assert compare.cell_summary(loaded, loaded.cells[0])["control"] == raw["control"]


def test_the_lerobot_engine_reports_what_the_loaded_policy_takes():
    policy = FakePolicy(0.0)
    with LeRobotEngine(policy_settings(), load=lambda _: (policy, "v9")) as engine:
        inputs = engine.policy_inputs(policy_settings())
    assert inputs.cameras == CAMERAS and inputs.state_dim == 7
    assert inputs.quant == "bfloat16" and inputs.manifest == {"lerobot_version": "v9"}


# --- functional runs --------------------------------------------------------------------


def replay_like(tmp_path: Path, frames: int) -> config_module.Config:
    """A dummy-served control cell: the functional checks need a chunk of actions per request."""
    path = write_config(tmp_path, cadence_s=0.1, frames=frames)
    path.write_text(
        path.read_text().replace("cadence_s = 0.1", "control = {hz=50, chunk=8, refill=4, dim=7}")
    )
    return config_module.load(path)


def test_a_functional_run_is_stamped_and_its_checks_pass(tmp_path):
    cfg = replay_like(tmp_path, frames=16)
    cell_dir = controller.run_cell(
        cfg, cfg.cell("c"), serving.select(cfg, "dummy"), None, None, functional=True
    )
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    assert manifest["performance_eligible"] is False
    assert manifest["functional_checks"] == {"passed": True, "problems": []}
    assert "preflight" not in manifest  # no idle-GPU gate on a functional run
    assert (cell_dir / "working-tree.patch").exists()


def test_a_performance_run_says_it_is_eligible_and_keeps_its_preflight(tmp_path):
    cfg = replay_like(tmp_path, frames=16)
    cell_dir = controller.run_cell(cfg, cfg.cell("c"), serving.select(cfg, "dummy"), None, None)
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    assert manifest["performance_eligible"] is True and "functional_checks" not in manifest
    assert "preflight" in manifest and not (cell_dir / "working-tree.patch").exists()


def test_a_failed_functional_check_keeps_the_directory_and_raises(tmp_path, monkeypatch):
    # Every measured request fails (the two warm-up calls succeed), so the checks cannot hold.
    use_fake_policy(monkeypatch, FakePolicy(0.01, fail_on=tuple(range(2, 50))))
    loaded = config_module.load(write_config(tmp_path, cadence_s=0.05, frames=4))
    with pytest.raises(controller.FunctionalChecksFailed, match="no request succeeded"):
        controller.run_cell(
            loaded,
            loaded.cell("c"),
            serving.select(loaded, "lerobot"),
            None,
            None,
            functional=True,
        )
    (cell_dir,) = (tmp_path / "runs").iterdir()
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    assert manifest["functional_checks"]["passed"] is False
    assert "the first request did not succeed" in manifest["functional_checks"]["problems"]


def test_closed_loop_cell_runs_back_to_back_and_round_trips(tmp_path):
    from harness import compare, report, results
    from harness.collect import collect

    path = write_config(tmp_path, cadence_s=0.1, frames=5)
    text = path.read_text().replace(
        "cadence_s = 0.1\nframes = 5", 'schedule = "closed-loop"\nduration_s = 0.08'
    )
    path.write_text(text)
    cfg = config_module.load(path)
    cell_dir = controller.run_cell(
        cfg, cfg.cell("c"), serving.select(cfg, "dummy"), stop_at=None, model_hash=None
    )
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    records = read_records(cell_dir / "records.jsonl")
    assert manifest["schedule"] == "closed-loop" and manifest["complete"] is True
    assert manifest["stop_reason"] == "completed" and manifest["cadence_s"] is None
    assert len(records) >= 3 and all(r.deadline is None and r.outcome == "ok" for r in records)
    summary = report.report(cell_dir)
    assert summary["throughput_rps"] > 0 and "deadline_misses" not in summary
    assert "miss_rate_at_cadence" not in summary
    out = tmp_path / "collected"
    collect([cell_dir], out)
    loaded = results.load(out)
    assert loaded.records(cell_dir.name) == records
    assert (
        compare.cell_summary(loaded, loaded.cells[0])["throughput_rps"] == summary["throughput_rps"]
    )
