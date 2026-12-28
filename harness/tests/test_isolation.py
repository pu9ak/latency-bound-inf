"""The memory-isolation experiment: worker engine, blocks, and what the analysis concludes."""

import csv
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from harness import blocks, config, interference, isolation, residents, sensor, serving
from harness.engines import worker
from harness.workers import protocol

CONFIG = Path(__file__).parents[2] / "configs/memory_isolation.toml"

FAKE_WORKER = """
import json, sys, time
print(json.dumps({"ready": True, "engine": "fake", "model": "m", "quant": "q"}), flush=True)
for line in sys.stdin:
    r = json.loads(line)
    now = time.monotonic()
    if r["input"] == 13:
        print(json.dumps({"id": r["id"], "error": "bad input"}), flush=True)
    elif r["input"] == 14:
        sys.exit(1)
    else:
        print(json.dumps({"id": r["id"], "t_start": now, "t_ready": now, "cap": r["cap_gbps"],
                          "stages_ms": {"inference": 1.0}, "n_actions": 5}), flush=True)
"""


@pytest.fixture
def fake_command(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    return (sys.executable, str(script))


# --- config ---


def test_cells_take_period_deadline_and_partition_from_their_policy():
    cell = config.load(CONFIG).cell("g1-pi05-20sm")
    assert (cell.cadence_s, cell.deadline_after_s, cell.sms_per_tenant) == (0.5, 0.2, (20,))
    assert cell.frames == 120  # 60 s
    assert cell.sharing == "mps-partitioned"


def test_an_id_with_a_label_is_the_same_cell_marked_as_a_repeat():
    loaded = config.load(CONFIG)
    assert loaded.cell("llama-A2@b03").label == "b03"
    assert loaded.cell("llama-A2@b03").id == "llama-A2"
    with pytest.raises(KeyError):
        loaded.cell("llama-A9@b03")


def config_text(**values: float) -> str:
    """The config with these settings of [sensor] and every policy changed, as before a step ran."""
    text = CONFIG.read_text()
    for name, value in values.items():
        text = re.sub(rf"^{name} = [\d.]+", f"{name} = {value}", text, flags=re.M)
    return text


def test_settings_that_no_step_has_measured_yet_are_refused(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(config_text(arithmetic_ms=7.0, cap_mbps=0.0, cap_gbps=0.0))
    loaded = config.load(path)
    assert config.unmeasured_settings(loaded, loaded.cell("llama-A3")) == []
    assert config.unmeasured_settings(loaded, loaded.cell("llama-A4")) == []
    assert "cap_mbps" in config.unmeasured_settings(loaded, loaded.cell("llama-A6"))[0]


def test_cameras_need_a_sensor_section_and_cpus_are_not_shared(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(CONFIG.read_text().replace("model_cpus = [2, 3]", "model_cpus = [3, 4]"))
    with pytest.raises(ValueError, match="share a CPU"):
        config.load(path)


# --- the worker engine ---


def test_a_worker_answers_reports_errors_and_says_when_it_died(fake_command, tmp_path):
    process = worker.Worker(list(fake_command), (), {}, tmp_path / "log")
    assert process.facts["engine"] == "fake"
    assert process.ask(1, 40.0)["cap"] == 40.0
    with pytest.raises(worker.WorkerFailed, match="bad input"):
        process.ask(13, 0.0)
    assert process.ask(2, 0.0)["n_actions"] == 5  # an error does not end the worker
    with pytest.raises(worker.WorkerFailed, match="exited"):
        process.ask(14, 0.0)
    process.stop()


def test_a_late_answer_stops_the_worker_so_it_cannot_answer_the_next_request(
    fake_command, tmp_path, monkeypatch
):
    process = worker.Worker(list(fake_command), (), {}, tmp_path / "log")
    monkeypatch.setattr(worker, "REPLY_TIMEOUT_S", 0.0)
    monkeypatch.setattr(worker.select, "select", lambda *a: ([], [], []))
    with pytest.raises(worker.WorkerFailed, match="no answer"):
        process.ask(1, 0.0)
    assert not process.alive


def test_workers_stay_up_between_cells_and_restart_on_another_partition(fake_command, tmp_path):
    class NoMps:
        active = False

        def __init__(self, *args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def env(self, tenant):
            return {}

    loaded = config.load(CONFIG)
    small, large = loaded.cell("g1-oft-14sm"), loaded.cell("g1-oft-20sm")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(residents, "Mps", NoMps)
        with residents.Residents(tmp_path, tmp_path) as up:
            up.start_mps(small)
            first = up.worker("m", fake_command, (), {})
            up.start_mps(small)
            assert up.worker("m", fake_command, (), {}) is first
            assert first.process.pid in up.pids()
            up.start_mps(large)
            assert not first.alive
            second = up.worker("m", fake_command, (), {})
        assert not second.alive


def test_the_worker_engine_serves_stack_b():
    selection = serving.select(config.load(CONFIG))
    assert (selection.engine, selection.client) == ("worker", "worker")


# --- blocks ---


def test_every_block_holds_every_arm_once_and_the_order_is_fixed():
    loaded = config.load(CONFIG)
    parts = blocks.parts(loaded, "main")
    assert parts == blocks.parts(loaded, "main")
    assert len(parts) == 2  # one model, 10 blocks in two jobs
    cells = [c for _, part in parts for c in part]
    assert len(cells) == len(set(cells)) == 80
    first = [c for c in parts[0][1] if c.endswith("@b01")]
    arms = [*(f"llama-A{i}" for i in range(1, 7)), "llama-A2-20sm", "llama-A3-20sm"]
    assert sorted(first) == sorted(f"{arm}@b01" for arm in arms)
    assert len({tuple(c[:-4] for c in parts[0][1][i : i + 8]) for i in range(0, 40, 8)}) > 1
    for start in range(0, 40, 8):  # one partition size after the other
        large = [c.split("@")[0].endswith("20sm") for c in parts[0][1][start : start + 8]]
        assert large in ([False] * 6 + [True] * 2, [True] * 2 + [False] * 6)


def test_the_first_step_runs_the_llm_there_and_back_and_the_curves_last():
    parts = blocks.parts(config.load(CONFIG), "g1")
    assert [policy for policy, _ in parts] == ["llama", "pi05", "oft", "curves"]
    names = [c.split("@")[0] for c in parts[0][1]]
    assert names == names[::-1] and len(names) == 14


def write_run(folder: Path, cell: str, block: str, camera_late=0, model_late=0, **changes):
    """A run of 100 epochs and 10 calls, of which so many are late."""
    run = folder / f"{cell}@{block}-x{len(list(folder.glob('*'))) if folder.exists() else 0}"
    run.mkdir(parents=True)
    arm = cell.split("-")[1]
    manifest = {
        "cell_id": cell, "label": block, "complete": True, "performance_eligible": True,
        "measurement_scope": "screened", "cadence_s": 1 / 3, "tenancy": {"sms_per_tenant": 8},
        "gpu_side": {"A1": "idle", "A5": "arithmetic"}.get(arm, "model"),
        "sensor": {"A2": "none", "A4": "arithmetic"}.get(arm, "cameras"),
        "sensor_settings": {"hz": 30.0},
    } | changes  # fmt: skip
    (run / "manifest.json").write_text(json.dumps(manifest))
    co_tenants = changes.get("co_tenants", [])
    with (run / "records.jsonl").open("w") as f:
        for i in range(10):
            t = 100 + i / 3
            answer = t + (0.3 if i < model_late else 0.1)
            record = {
                "req_id": i, "t_arrival": t, "t_send": t, "t_first_token": None,
                "t_last_token": t + 0.09, "t_usable": answer, "deadline": t + 0.2,
                "n_prompt_tokens": None,
                "n_output_tokens": None, "output_text": "", "engine_prompt_ms": None,
                "engine_decode_ms": None, "engine": "e", "model": "m", "quant": "q",
                "power_mode": "p", "engine_stages_ms": {"preprocess": 5.0, "inference": 80.0},
                "t_scheduled": t, "timing": "scheduled", "co_tenants": co_tenants,
            }  # fmt: skip
            f.write(json.dumps(record) + "\n")
    with (run / "cameras.csv").open("w") as f:
        f.write("stream,epoch,t_release,t_start,t_done,cpu_ms,bytes,throttled_ms,outcome,active\n")
        for epoch in range(-10, 120):  # starts before and ends after the measured time
            release = 100 + (epoch + 0.001) / 30
            for stream in (0, 1):
                late = stream == 1 and (epoch < camera_late or epoch >= 100)
                done = release + (0.04 if late else 0.01)
                row = (stream, epoch, f"{release:.6f}", release, f"{done:.6f}", 9, 64, 0, "ok", 0)
                f.write(",".join(map(str, row)) + "\n")
    return run


def test_a_part_resumes_and_does_not_count_runs_that_someone_else_disturbed(tmp_path):
    good = write_run(tmp_path, "oft-A1", "b01")
    write_run(tmp_path, "oft-A2", "b01", complete=False)
    write_run(tmp_path, "oft-A3", "b01", co_tenants=[{"pid": 1, "name": "python"}])
    write_run(tmp_path, "oft-A4", "b01", measurement_scope="functional")
    (tmp_path / "curves").mkdir()  # g1 writes the curves next to its runs
    (tmp_path / "curves/manifest.json").write_text("{}")
    assert blocks.runs(tmp_path) == {"oft-A1@b01": [good]}


# --- the analysis ---


def test_an_epoch_is_missed_if_any_stream_is_late_and_only_measured_time_counts(tmp_path):
    row = isolation.summary(write_run(tmp_path, "oft-A3", "b01", camera_late=7, model_late=2))
    assert row["epochs"] == 100
    assert row["camera_miss"] == pytest.approx(7)
    assert row["frame_miss"] == pytest.approx(3.5)
    assert row["model_miss"] == pytest.approx(20)
    assert row["latency_p99"] == pytest.approx(300)
    assert row["busy_ms"] == 80.0


def campaign(folder: Path, **late: tuple[int, int]) -> list[dict]:
    for block in ("b01", "b02", "b03"):
        for arm in blocks.ARMS:
            cameras, model = late.get(arm, (0, 0))
            write_run(folder, f"oft-{arm}", block, camera_late=cameras, model_late=model)
    return isolation.summaries(folder)


def test_the_claim_holds_when_only_memory_traffic_explains_the_misses(tmp_path):
    lines = isolation.verdicts(campaign(tmp_path, A3=(10, 4), A5=(1, 0), A6=(2, 1)), "oft")
    assert [": holds" in line for line in lines] == [True] * 4, lines


def test_the_claim_falls_when_arithmetic_does_as_much_harm(tmp_path):
    lines = isolation.verdicts(campaign(tmp_path, A3=(10, 4), A5=(8, 0), A6=(2, 1)), "oft")
    assert lines[0].startswith("model makes cameras miss: DROP, A5")
    assert ": holds" in lines[1]


def test_the_claim_falls_when_nothing_is_missed_or_the_cap_hurts(tmp_path):
    lines = isolation.verdicts(campaign(tmp_path, A3=(10, 0), A6=(2, 3)), "oft")
    assert lines[1].startswith("cameras make model miss: DROP, only")
    assert lines[3].startswith("the cap helps the model: DROP, it adds")


def test_the_paired_interval_uses_the_differences_within_blocks():
    mean, low, high = isolation.interval(isolation.np.array([1.0, 2.0, 3.0]))
    assert mean == 2.0
    assert (low, high) == pytest.approx((2 - 4.30 / 3**0.5, 2 + 4.30 / 3**0.5))


def test_the_screen_compares_each_side_with_itself_alone(tmp_path):
    for block in ("b01", "b02"):
        idle = {"gpu_side": "idle"}
        write_run(tmp_path, "g1-cameras", block, camera_late=2, **idle)
        write_run(tmp_path, "g1-llama-8sm", block, sensor="none")
        write_run(tmp_path, "g1-llama-8sm-cameras", block, camera_late=12, sensor="cameras")
    (cameras, model) = isolation.screen(isolation.mean_rows(isolation.summaries(tmp_path)))
    assert cameras[:2] == ("cameras next to llama-8sm", True) and "2.00 -> 12.00%" in cameras[2]
    assert model[:2] == ("llama-8sm next to cameras", False) and "+0.0%" in model[2]


def test_a_curve_bends_where_latency_starts_to_stay_high():
    def point(aggressor, work, gbps, ns):
        traffic = dict.fromkeys(isolation.TRAFFIC, 0.0) | {"gpu_rd_bytes": gbps}
        return {"victim": "cpu", "aggressor": aggressor, "kind": "read", "work": work, "ns": ns,
                **traffic}  # fmt: skip

    points = [point("none", "0", 0, 100), point("gpu", "9", 50, 120), point("gpu", "5", 90, 105),
              point("gpu", "3", 150, 130), point("gpu", "0", 200, 300)]  # fmt: skip
    assert isolation.bend(points, "cpu", "gpu") == (150, 200)
    flat = [p | {"ns": 100} for p in points]
    assert isolation.math.isnan(isolation.bend(flat, "cpu", "gpu")[0])


def test_software_decoding_uses_its_own_clip_and_the_cameras_use_real_footage(tmp_path):
    loaded = config.load(CONFIG)
    for cell, mode, clip in [
        ("g1-cameras", "decoded", loaded.sensor.clip),
        ("g1-cameras-hardware", "hardware", loaded.sensor.clip),
        ("g2-both", "software", loaded.sensor.software_clip),
    ]:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(sensor.native, "binary", lambda name: Path(name))
            argv = sensor.command(loaded.sensor, loaded.cell(cell), tmp_path)
        assert argv[argv.index("--mode") + 1] == mode
        assert argv[argv.index("--clip") + 1] == str(clip)
        assert argv[argv.index("--streams") + 1] == ("30" if cell == "g2-both" else "14")


def test_a_policy_that_cannot_be_capped_does_not_block_the_capped_arm(tmp_path):
    path = tmp_path / "c.toml"
    text = config_text(cap_mbps=60000.0, cap_gbps=0.0)
    path.write_text(
        text + '[[cells]]\nid = "pi05-A6"\npolicy = "pi05"\nsensor = "cameras"\n'
        "capped = true\nduration_s = 60.0\n"
    )
    loaded = config.load(path)
    assert config.unmeasured_settings(loaded, loaded.cell("pi05-A6")) == []
    assert config.unmeasured_settings(loaded, loaded.cell("llama-A6")) == [
        "[policies.llama] cap_gbps"
    ]


def test_a_saved_copy_gives_the_same_numbers_and_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(isolation, "GZIP_ABOVE_BYTES", 1000)  # the test's files are small
    run = write_run(tmp_path / "g1", "oft-A3", "b01", camera_late=7, model_late=2)
    before = isolation.summaries(tmp_path / "g1")
    isolation.save(tmp_path / "g1", tmp_path / "saved")
    copy = tmp_path / "saved/raw" / run.name
    assert (copy / "cameras.csv.gz").exists() and not (copy / "cameras.csv").exists()
    assert isolation.summaries(tmp_path / "saved/raw") == before
    (run / "cameras.csv").write_text("changed")
    isolation.save(tmp_path / "g1", tmp_path / "saved")
    assert isolation.summaries(tmp_path / "saved/raw") == before


def test_a_saved_copy_does_not_name_other_people(tmp_path):
    run = write_run(tmp_path / "g1", "oft-A3", "b01", camera_late=0, model_late=0)
    path = run / "manifest.json"
    theirs = {**json.loads(path.read_text()), "note": "/data/projects/someone/x /home/some.one/y"}
    path.write_text(json.dumps(theirs))
    isolation.save(tmp_path / "g1", tmp_path / "saved")
    saved = json.loads((tmp_path / "saved/raw" / run.name / "manifest.json").read_text())
    assert saved["note"] == "/data/projects/labmate/x /home/labmate/y"


def test_seconds_with_outside_memory_traffic_are_counted():
    t = np.arange(0, 60.0, 0.01)
    steady = 17e9 * t  # our own work: 17 GB every second
    assert isolation.traffic_bursts(t, steady) == 0
    burst = steady + 30e9 * np.clip(t - 20, 0, 3)  # 30 GB/s more for 3 of the 59 whole seconds
    assert isolation.traffic_bursts(t, burst) == pytest.approx(100 * 3 / 59)


def test_a_slow_phase_does_not_save_up_allowance_for_the_next_one(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(protocol.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(protocol.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    pacer = protocol.Pacer()
    pacer.start(1.0)  # 1 GB/s
    clock[0] = 10.0
    pacer.spend(1e9)  # took 10 s, 1 s would have been allowed: no pause
    assert pacer.paused_s == 0
    pacer.spend(1e9)  # immediately after: due 1 s later
    assert (clock[0], pacer.paused_s) == (11.0, 1.0)


# --- the robot's CPU work ---


def test_robot_cells_pass_each_task_its_cores_arithmetic_and_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(sensor.native, "binary", lambda name: Path(name))
    loaded = config.load(CONFIG)

    def tasks(cell: str) -> dict[str, list[str]]:
        argv = sensor.command(loaded.sensor, loaded.cell(cell), tmp_path)
        texts = [b for a, b in zip(argv, argv[1:], strict=False) if a == "--task"]
        return {t.split(",")[0]: t.split(",")[1:] for t in texts}

    real, spin, capped = (tasks(f"oft-perception-{a}") for a in ("A3", "A4", "A6"))
    assert list(real) == ["costmap", "kdnn", "sgm", "cameras"]
    assert real["costmap"] == ["10.0", "4+5+6+7", "0", "0"]
    assert float(spin["sgm"][2]) > 0 and spin["sgm"][3] == "0"
    assert float(capped["sgm"][3]) > 0 and capped["cameras"][3] == "0.0"  # cameras: never capped


def test_robot_tasks_that_share_a_core_are_refused(tmp_path):
    path = tmp_path / "c.toml"
    path.write_text(CONFIG.read_text().replace("cpus = [8, 9]\n", "cpus = [7, 8]\n"))
    with pytest.raises(ValueError, match="share a CPU"):
        config.load(path)


def test_a_policy_sees_the_newest_robot_pictures_in_its_own_order(tmp_path):
    import numpy as np

    seen = {"wrist": np.zeros((256, 256, 3), np.uint8), "a": np.zeros((256, 256, 3), np.uint8)}
    path = tmp_path / "pictures"
    assert protocol.with_robot_pictures(seen, ["a", "wrist"], path) is seen  # no robot runs
    pictures = np.zeros((2, 4, 256, 256, 3), np.uint8)
    pictures[1] = np.arange(1, 5)[:, None, None, None]  # picture 7 is in slot 1
    path.write_bytes(np.uint64(7).tobytes() + pictures.tobytes())
    changed = protocol.with_robot_pictures(seen, ["a", "wrist"], path)
    assert (changed["a"].max(), changed["wrist"].max()) == (1, 2)
    keys = [f"observation.images.{k}" for k in ("image2", "empty_camera_0", "image")]
    assert protocol.real_views(keys) == ["observation.images.image", "observation.images.image2"]


def test_robot_steps_run_every_arm_of_both_kinds_of_work_and_share_the_model_alone():
    parts = blocks.parts(config.load(CONFIG), "robots")
    assert [policy for policy, _ in parts] == ["pi05", "oft", "pi05", "oft"]
    first = {name.split("@")[0] for name in parts[0][1]}
    arms = {
        f"pi05-{w}-{a}" for w in ("perception", "tracking") for a in ("A1", "A3", "A4", "A5", "A6")
    }
    assert first == arms | {"pi05-robot-A2"}
    assert len(parts[0][1]) == 5 * len(first)


def test_deadlines_are_the_task_s_own_or_ripple_s_rule_capped_at_the_period():
    import numpy as np

    settings = {"robot": {"sets": {"w": ["own", "slack", "tight"]}, "tasks": {
        "own": {"deadline_ms": 40.0, "hz": 20.0}, "slack": {"deadline_ms": 0, "hz": 10.0},
        "tight": {"deadline_ms": 0, "hz": 10.0}}}}  # fmt: skip
    times = {"own": 5.0, "slack": 20.0, "tight": 80.0}
    row = {"cell": "p-w-A1", "tasks": {k: {"ms": np.full(9, v)} for k, v in times.items()}}
    due = isolation.deadlines([row], {"sensor_settings": settings}, "p", "w")
    assert due == {"own": 40.0, "slack": 30.0, "tight": 100.0}


# --- interference ---


def test_other_programs_on_the_measured_cores_disturb_a_run():
    def row(t, who, name, cpu, cpu_s, wait_s=""):
        return {"t": t, "who": who, "name": name, "pid": 1, "cpu": cpu, "cpu_s": cpu_s,
                "wait_s": wait_s}  # fmt: skip

    quiet = [row(5, "ours", "robot", 4, 0.9, 0.002), row(5, "kernel", "kworker", 5, 0.5)]
    found = interference.disturbance(quiet, {4, 5}, 0.0, 10.0)
    assert not found["disturbed"] and found["ours_waited_ms"] == pytest.approx(2)
    elsewhere = [*quiet, row(6, "other", "python", 0, 1.0)]  # on a harness core
    assert not interference.disturbance(elsewhere, {4, 5}, 0.0, 10.0)["disturbed"]
    burst = interference.disturbance([*quiet, row(6, "other", "gcc", 4, 0.3)], {4, 5}, 0.0, 10.0)
    assert burst["disturbed"] and burst["others_top"] == "gcc 0.3 s"  # 15% of one second


def test_the_sampler_tells_ours_from_others(tmp_path):
    with interference.Interference(tmp_path / "i.csv"):
        burn = subprocess.Popen([sys.executable, "-c", "while True: pass"])
        time.sleep(2.6)
        burn.kill()
        burn.wait()
    rows = list(csv.DictReader((tmp_path / "i.csv").open()))
    mine = [r for r in rows if int(r["pid"]) == burn.pid]
    assert mine and {r["who"] for r in mine} == {"ours"}  # a child of this process


def test_short_lived_programs_and_a_waiting_sensor_disturb_a_run_too():
    def row(t, who, name, cpu, cpu_s, wait_s=""):
        return {"t": t, "who": who, "name": name, "cpu": cpu, "cpu_s": cpu_s, "wait_s": wait_s}

    loop = [row(t, "gone", "", -1, 0.1) for t in range(1, 11)]
    found = interference.disturbance(loop, {4, 5}, 0.0, 10.0)
    assert found["disturbed"] and found["others_top"] == "short-lived programs 1.0 s"
    late = [row(5, "ours", "robot-1a2b", 4, 0.5, 0.03)]
    assert interference.disturbance(late, {4, 5}, 0.0, 10.0, sensor_cores=2)["disturbed"]
    assert not interference.disturbance(late, {4, 5}, 0.0, 10.0, sensor_cores=10)["disturbed"]
