"""Deadline and replay regressions. No hardware, network or wall-clock thresholds."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from harness import action_queue, analysis, config, controller, device, feeder, workload
from harness.action_queue import ActionQueue
from harness.engines.base import Reply
from harness.engines.openai_chat import send
from harness.records import read_records, write_records
from harness.replay import prepare_episode

CONFIGS = Path(__file__).parents[2] / "configs"
ENGINE = SimpleNamespace(name="mock", version="1", endpoint=None)


def inputs_for(cfg, bodies):
    """The inputs the config's stack would prepare, with the bodies given."""
    ids = [str(i) for i in range(len(bodies))]
    if cfg.stack == "A":
        model = cfg.model
        return workload.StackAInputs(
            ids, bodies, "model", "q", {}, labels=model.labels, max_tokens=model.max_tokens
        )
    replay = cfg.observations is not None and cfg.observations.source == "so100"
    return workload.StackBInputs(ids, bodies, "model", "q", {}, episode=replay)


def measure(monkeypatch, cfg, cell, respond, bodies, clock):
    @asynccontextmanager
    async def session(endpoint):
        yield respond

    client = SimpleNamespace(session=session)
    inputs = inputs_for(cfg, bodies)
    run = feeder.MailboxRun()
    monkeypatch.setattr(controller, "power_mode", lambda: "test")
    monkeypatch.setattr(controller, "time", clock)
    asyncio.run(
        controller.measure(
            ENGINE,
            client,
            replace(cfg, harness=replace(cfg.harness, warmup_frames=0)),
            cell,
            inputs,
            run,
            None,
        )
    )
    return run


@pytest.mark.parametrize(
    "label,error",
    [("keep", False), (" drop ", False), ("", True), ("keep drop", True), ("cloud", True)],
)
def test_scheduled_cutoff_and_label(monkeypatch, tmp_path, label, error):
    cfg = config.load(CONFIGS / "stack_a.toml")
    cell = replace(cfg.cells[0], frames=1, cadence_s=1.5)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def wake(target):
        clock.now = target + 0.004

    async def reply(body):
        clock.now += 1.498
        return Reply(clock.now, clock.now, label, 1, 1, None, None)

    monkeypatch.setattr(feeder, "time", clock)
    monkeypatch.setattr(feeder, "sleep_until", wake)
    run = measure(monkeypatch, cfg, cell, reply, [None], clock)
    path = tmp_path / "records.jsonl"
    write_records(path, run.records)
    (row,) = read_records(path)
    assert row.deadline == row.t_scheduled + 1.5
    assert row.missed and row.t_last_token < row.t_arrival + 1.5
    assert (row.outcome == "error") == error
    assert (row.t_usable is None) == error
    assert analysis.miss_rate_at([row], 1.5) == 1
    if not error:
        assert row.latency_s == pytest.approx(1.502)
        assert sum(analysis.stages_ms(row).values()) == pytest.approx(1502)
        legacy = replace(row, timing=None, t_usable=None, deadline=row.t_arrival + 1.5)
        assert not legacy.missed and legacy.latency_s == pytest.approx(1.498)


def test_stream_requires_content():
    async def check():
        transport = httpx.MockTransport(lambda req: httpx.Response(200, text="data: [DONE]\n\n"))
        async with httpx.AsyncClient(transport=transport) as client:
            await send(client, "http://fixture", b"{}")

    with pytest.raises(ValueError, match="empty"):
        asyncio.run(check())


def test_process_query_cannot_block_consumer(monkeypatch):
    entered, release = Event(), Event()

    def query(pids):
        entered.set()
        release.wait(5)
        return []

    monkeypatch.setattr(device, "gpu_co_tenants", query)
    cfg = config.load(CONFIGS / "stack_a.toml")
    cell = replace(cfg.cells[0], frames=1)

    async def ready(target):
        pass

    monkeypatch.setattr(feeder, "sleep_until", ready)

    async def reply(body):
        return Reply(0.0, 0.0, "keep", 1, 1, None, None)

    with device.ProcessSampler(set()) as sampler:
        try:
            assert entered.wait(2)
            run = measure(
                monkeypatch, cfg, cell, reply, [None], SimpleNamespace(monotonic=lambda: 0.0)
            )
            assert run.records[0].outcome == "ok" and not sampler.samples
        finally:
            release.set()
    assert len(sampler.samples) == 1
    record = run.records[0]
    record.t_send = 10
    sampler.samples = [
        dict(start=9, end=9.5, processes=[{"pid": 1}]),
        dict(start=9.7, end=10.1, processes=[]),
    ]
    sampler.attach([record], {})
    assert record.t_process_sample == 9.5 and record.co_tenants == [{"pid": 1}]


@pytest.mark.parametrize(
    "delay,miss,empty",
    [
        (0.8, False, 0),
        (25 / 30, False, 0),
        (0.85, True, 0),
        (26 / 30, True, 0),
        (0.87, True, 1),
        (0.901, True, 2),
    ],
)
def test_expiration_and_overlap(monkeypatch, delay, miss, empty):
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(action_queue, "time", clock)
    q = ActionQueue(30, 50, 6)
    q.install(np.zeros((50, 6)), 0, 0, 0)
    q.origin = 0.0
    for tick in range(1, 26):
        q.dispatch(tick)
    cutoff = q.due(q.covered_until())
    clock.now = q.due(25) + delay
    installed = q.install(np.ones((50, 6)), 25, q.due(25), 1)
    assert (installed > cutoff) == miss
    slots = [q.dispatch(tick) for tick in range(26, 76)]
    assert sum(slot is None for slot in slots) == empty
    for tick, slot in enumerate(slots, 26):
        if slot:
            expected = int(round(q.due(tick) * 1e9) >= round(installed * 1e9))
            assert slot.request == expected and np.all(slot.command == expected)
    assert not q.actions


@pytest.mark.parametrize(
    "data", [np.full((50, 6), np.nan), np.zeros((50, 5)), np.zeros((49, 6)), None]
)
def test_bad_chunk_rejected(data):
    q = ActionQueue(30, 50, 6)
    with pytest.raises(ValueError):
        q.install(data, 0, 0, 0)
    assert not q.actions


def test_single_flight_stall_and_recovery(monkeypatch):
    cfg = config.load(CONFIGS / "stack_b_replay.toml")
    cell = replace(cfg.cells[0], frames=70)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    gate = asyncio.Event()

    async def wake(target):
        await asyncio.sleep(0)
        clock.now = target
        if len(calls) == 2 and target >= calls[0][1] + 52 / 30:
            gate.set()
            await asyncio.sleep(0)

    monkeypatch.setattr(action_queue, "time", clock)
    monkeypatch.setattr(action_queue, "sleep_until", wake)
    calls = []

    async def reply(body):
        calls.append((body, clock.now))
        if body == 25:
            await gate.wait()
        return Reply(
            None, clock.now, "", None, None, None, None, n_actions=50, actions=np.zeros((50, 6))
        )

    run = measure(monkeypatch, cfg, cell, reply, list(range(70)), clock)
    assert [x[0] for x in calls] == [0, 25]
    assert run.records[0].missed is None
    assert run.records[1].missed
    assert len(run.control_ticks) == 70
    assert run.control_ticks[-1]["request"] == 1
    assert [t["tick"] for t in run.control_ticks if t["request"] is None] == [51]
    manifest = {
        "control": {"hz": 30},
        "control_ticks": run.control_ticks,
        "ticks_requested": 70,
        "timing": "scheduled",
    }
    summary = analysis.cell_metrics(manifest, run.records, device_trace(), [])
    assert "miss_rate_at_cadence" not in summary
    assert summary["deadline_misses"]["missed"] == 1
    assert summary["control"]["empty_ticks"] == 1
    assert summary["control"]["stall_ms"] == pytest.approx(1000 / 30)
    assert summary["n_requests"] == 1


def device_trace():
    return analysis.DeviceTrace([])


def test_so100_frame_mapping_and_no_silent_wrap():
    class Episode(list):
        fps = 30

    row = {
        "episode_index": 0,
        "frame_index": 0,
        "timestamp": 0.0,
        "task": "pick",
        "observation.state": np.zeros(6),
        "observation.images.top": np.zeros((3, 480, 640), np.uint8),
        "observation.images.wrist": np.ones((3, 480, 640), np.uint8),
    }
    data = Episode([row])
    _, [(obs, task)], _ = prepare_episode(data, 0, 1)
    assert task == "pick" and obs["observation.images.camera1"].shape == (480, 640, 3)
    assert obs["observation.images.camera2"].all() and "observation.images.camera3" not in obs
    with pytest.raises(ValueError):
        prepare_episode(data, 0, 2)
    row["frame_index"] = 1
    with pytest.raises(ValueError):
        prepare_episode(data, 0, 1)


def test_late_dispatch_cannot_use_a_retroactive_replacement(monkeypatch):
    clock = SimpleNamespace(monotonic=lambda: 1.01)
    monkeypatch.setattr(action_queue, "time", clock)
    queue = ActionQueue(30, 50, 6)
    queue.install(np.zeros((50, 6)), 0, 0, 0)
    queue.origin = 0
    # The consumer has only dispatched 29 commands although wall time passed tick 30.
    for tick in range(1, 30):
        queue.dispatch(tick)
    queue.install(np.ones((50, 6)), 29, 29 / 30, 1)
    assert queue.dispatch(30).request == 0
    assert queue.dispatch(31).request == 1


def test_fully_expired_prediction_cannot_extend_queue(monkeypatch):
    clock = SimpleNamespace(now=0)
    clock.monotonic = lambda: clock.now
    monkeypatch.setattr(action_queue, "time", clock)
    queue = ActionQueue(30, 50, 6)
    queue.install(np.zeros((50, 6)), 0, 0, 0)
    queue.origin = 0
    for tick in range(1, 51):
        queue.dispatch(tick)
    clock.now = 4
    with pytest.raises(ValueError, match="expired"):
        queue.install(np.ones((50, 6)), 25, 25 / 30, 1)
    assert not queue.actions


def test_invalid_refill_records_error_and_retries(monkeypatch):
    cfg = config.load(CONFIGS / "stack_b_replay.toml")
    cell = replace(cfg.cells[0], frames=70)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def wake(target):
        await asyncio.sleep(0)
        clock.now = target

    monkeypatch.setattr(action_queue, "time", clock)
    monkeypatch.setattr(action_queue, "sleep_until", wake)

    async def reply(body):
        commands = np.full((50, 6), np.nan) if body == 25 else np.zeros((50, 6))
        return Reply(None, clock.now, "", None, None, None, None, n_actions=50, actions=commands)

    run = measure(monkeypatch, cfg, cell, reply, list(range(70)), clock)
    assert [r.control_tick for r in run.records] == [0, 25, 26]
    assert run.records[1].outcome == "error" and run.records[1].missed
    assert run.records[2].outcome == "ok"
    assert len(run.control_ticks) == 70
    assert all(t["request"] is not None for t in run.control_ticks)


def test_control_stop_does_not_claim_unexecuted_ticks(monkeypatch):
    cfg = config.load(CONFIGS / "stack_b_replay.toml")
    cell = replace(cfg.cells[0], frames=70)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def wake(target):
        clock.now = target

    async def reply(frame, tick, queue):
        queue.install(np.zeros((50, 6)), tick, frame.t_scheduled, frame.frame_id)
        return SimpleNamespace(outcome="ok")

    monkeypatch.setattr(action_queue, "time", clock)
    monkeypatch.setattr(action_queue, "sleep_until", wake)
    run = feeder.MailboxRun()
    asyncio.run(action_queue.run_control(run, reply, list(range(70)), cell, 0, 10 / 30, 0.1))
    assert [t["tick"] for t in run.control_ticks] == list(range(1, 10))
    assert run.frames_emitted == 1


def test_starvation_refill_gets_next_tick_deadline_not_zero_budget(monkeypatch):
    cfg = config.load(CONFIGS / "stack_b_replay.toml")
    cell = replace(cfg.cells[0], frames=55)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now
    seen = []

    async def wake(target):
        await asyncio.sleep(0)
        clock.now = target

    monkeypatch.setattr(action_queue, "time", clock)
    monkeypatch.setattr(action_queue, "sleep_until", wake)

    async def reply(frame, tick, queue):
        seen.append((tick, frame.t_scheduled, frame.deadline))
        # Fail refills until tick 51 when the queue is completely empty (left == 0).
        if tick == 0 or tick >= 51:
            queue.install(np.zeros((50, 6)), tick, frame.t_scheduled, frame.frame_id)
            return SimpleNamespace(outcome="ok")
        return SimpleNamespace(outcome="error", error="bad")

    run = feeder.MailboxRun()
    asyncio.run(action_queue.run_control(run, reply, list(range(55)), cell, 0, None, 0.1))
    # Tick 50 still had 0 remaining after consuming the last action; its retry at left == 0
    # must target tick 51 (positive budget 1/30 s), not tick 50 (0 s budget).
    starved = [(tick, due, cutoff) for tick, due, cutoff in seen if tick >= 50]
    assert starved
    tick, due, cutoff = starved[0]
    assert cutoff == pytest.approx(due + 1 / 30)


def test_stack_a_label_error_is_not_clobbered_by_missing_timestamp(monkeypatch):
    cfg = config.load(CONFIGS / "stack_a.toml")
    cell = replace(cfg.cells[0], frames=1, cadence_s=1.0)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def wake(target):
        clock.now = target

    async def reply(body):
        return Reply(None, None, "cloud", 1, 1, None, None)

    monkeypatch.setattr(feeder, "time", clock)
    monkeypatch.setattr(feeder, "sleep_until", wake)
    run = measure(monkeypatch, cfg, cell, reply, [None], clock)
    assert run.records[0].outcome == "error"
    assert "invalid label" in run.records[0].error


@pytest.mark.parametrize(
    "n_actions,actions,match",
    [
        (0, None, "invalid action count"),
        (4, np.full((4, 6), np.nan), "non-finite"),
        (4, np.zeros((4,)), "2D"),
        (4, np.zeros((3, 6)), "mismatch"),
    ],
)
def test_periodic_stack_b_validates_action_chunks(monkeypatch, n_actions, actions, match):
    cfg = config.load(CONFIGS / "stack_b.toml")
    cell = replace(cfg.cells[0], frames=1, cadence_s=1.0)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def wake(target):
        clock.now = target

    async def reply(body):
        return Reply(
            None, clock.now + 0.1, "", None, None, None, None, n_actions=n_actions, actions=actions
        )

    monkeypatch.setattr(feeder, "time", clock)
    monkeypatch.setattr(feeder, "sleep_until", wake)
    run = measure(monkeypatch, cfg, cell, reply, [None], clock)
    assert run.records[0].outcome == "error"
    assert match in run.records[0].error


def test_so100_replay_refuses_modulo_wrap(monkeypatch):
    cfg = config.load(CONFIGS / "stack_b_replay.toml")
    cell = replace(cfg.cells[0], frames=2, cadence_s=0.1, control=None)
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    async def wake(target):
        clock.now = target

    async def reply(body):
        return Reply(
            None, clock.now, "", None, None, None, None, n_actions=50, actions=np.zeros((50, 6))
        )

    monkeypatch.setattr(feeder, "time", clock)
    monkeypatch.setattr(feeder, "sleep_until", wake)
    with pytest.raises(ValueError, match="exhausted"):
        measure(monkeypatch, cfg, cell, reply, [0], clock)


def test_probe_matches_controller_case_sensitive_label_contract(tmp_path, monkeypatch):
    import argparse
    import json
    from contextlib import contextmanager

    from harness import probe as probe_module

    answers = iter([" keep ", "KEEP", "keep", "KEEP"])

    @asynccontextmanager
    async def session(endpoint):
        async def send(body):
            return Reply(0.0, 0.01, next(answers), 10, 1, 5.0, 0.1)

        yield send

    @contextmanager
    def fake_engine(serving, cfg, log_dir):
        yield SimpleNamespace(endpoint="http://fixture")

    client = SimpleNamespace(prepare=lambda png, prompt, max_tok: b"{}", session=session)
    monkeypatch.setattr(probe_module, "make_client", lambda s, c: client)
    monkeypatch.setattr(probe_module, "make_engine", fake_engine)
    args = argparse.Namespace(
        config=CONFIGS / "stack_a.toml",
        n=2,
        every=1,
        tiles=None,
        engine="dummy",
        log_dir=str(tmp_path / "probe"),
    )
    asyncio.run(probe_module.probe(args))
    rows = [
        json.loads(line) for line in (tmp_path / "probe" / "probe.jsonl").read_text().splitlines()
    ]
    assert [r["is_label"] for r in rows] == [True, False]
