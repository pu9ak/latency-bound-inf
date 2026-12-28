"""One fresh engine group, with actual controller scheduling and complete outcomes."""

import argparse
import asyncio
import ctypes
import hashlib
import json
import os
import re
import signal
import subprocess
import time
import uuid
from contextlib import ExitStack, asynccontextmanager
from dataclasses import asdict, replace
from pathlib import Path

from campaign_common import REPO, identity, process_clock, sha, stop, wait_ready, write

from harness import config as configs
from harness import controller, serving
from harness.engines import lerobot, openai_chat
from harness.feeder import MailboxRun
from harness.mps import Mps
from harness.tiles import load_tiles
from harness.workload import stack_a_inputs, stack_b_inputs


class Barrier:
    def __init__(self, count, gap):
        self.count, self.gap = count, gap
        self.ready = 0
        self.event = asyncio.Event()
        self.start = None

    async def __call__(self):
        self.ready += 1
        if self.ready == self.count:
            self.start = time.monotonic() + self.gap
            self.event.set()
        await self.event.wait()
        return self.start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    out = args.job.parent
    condition = job["condition"]
    robot = condition.startswith("B")
    cfg = configs.load(Path(job["config"]))
    cell = cfg.cells[0]
    selection = serving.select(cfg, "dummy" if job.get("dummy") else None)
    allowed = job["inference_cpus"]
    os.sched_setaffinity(0, allowed)
    meta = dict(
        run_id=str(uuid.uuid4()),
        clock="CLOCK_MONOTONIC",
        units="seconds",
        job=job,
        complete=False,
        tenants=[],
        owned=[],
        worker_sha256=sha(__file__),
    )
    processes = []
    runs = []
    old_events, old_act = openai_chat.engine_events, lerobot.LeRobotEngine.act
    native, policies = [], []
    interrupted = False

    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    signal.signal(signal.SIGINT, interrupt)

    def register(pid, role):
        meta["owned"].append(dict(pid=pid, identity=identity(pid), role=role))
        write(out / "manifest.json", meta)

    def events(boundary, sent, received):
        native.append(dict(boundary=boundary, sent=sent, received=received))
        return old_events(boundary, sent, received)

    def act(engine, observation, task):
        start, cpu, thread = time.monotonic(), time.process_time_ns(), time.thread_time_ns()
        try:
            result = old_act(engine, observation, task)
            policies.append(
                dict(
                    start=start,
                    end=time.monotonic(),
                    cpu_ns=time.process_time_ns() - cpu,
                    thread_cpu_ns=time.thread_time_ns() - thread,
                    action_sha256=__import__("hashlib")
                    .sha256(result.actions.tobytes())
                    .hexdigest(),
                    actions=result.actions.tolist(),
                )
            )
            return result
        except BaseException as exc:
            policies.append(dict(start=start, end=time.monotonic(), error=repr(exc)))
            raise

    capturing = False
    nvtx = None
    if job.get("nsys_session"):
        nvtx = ctypes.CDLL(str(REPO / "build/campaign/nvtx.so"))
        nvtx.begin_range.argtypes = [ctypes.c_char_p]
        nvtx.begin_range.restype = ctypes.c_ulonglong
        nvtx.end_range.argtypes = [ctypes.c_ulonglong]

    def capture_start():
        nonlocal capturing
        if not job.get("nsys_session"):
            return
        args_nsys = [
            "nsys",
            "start",
            "--session=" + job["nsys_session"],
            "--output=" + str(out / "profile"),
            "--sample=none",
            "--cpuctxsw=process-tree",
        ]
        args_nsys += job.get("nsys_metrics", [])
        started = time.monotonic_ns()
        answer = subprocess.run(args_nsys, capture_output=True, text=True, timeout=60)
        meta["collector_start"] = dict(
            command=args_nsys,
            before_ns=started,
            after_ns=time.monotonic_ns(),
            returncode=answer.returncode,
            stdout=answer.stdout,
            stderr=answer.stderr,
        )
        write(out / "manifest.json", meta)
        if answer.returncode:
            raise RuntimeError("Nsight collection start failed")
        capturing = True

    def capture_stop():
        nonlocal capturing
        if not capturing:
            return
        answer = subprocess.run(
            ["nsys", "stop", "--session=" + job["nsys_session"]],
            capture_output=True,
            text=True,
            timeout=120,
        )
        capturing = False
        meta["collector_stop"] = dict(
            returncode=answer.returncode, stdout=answer.stdout, stderr=answer.stderr
        )
        if answer.returncode:
            raise RuntimeError("Nsight stop failed")

    def meter(client, engine, tenant):
        old_session = client.session
        calls = meta["tenants"][tenant]["calls"] = []
        clock = process_clock(next(iter(engine.pids())))

        @asynccontextmanager
        async def session(endpoint):
            async with old_session(endpoint) as send:

                async def metered(body):
                    req_id = len(calls) - cfg.harness.warmup_frames
                    label = f"campaign tenant {tenant} request {req_id}"
                    push_before = time.monotonic_ns()
                    range_id = nvtx.begin_range(label.encode()) if nvtx else None
                    push_after = time.monotonic_ns()
                    started, cpu = time.monotonic(), time.process_time_ns()
                    engine_cpu = time.clock_gettime_ns(clock)
                    try:
                        return await send(body)
                    finally:
                        pop_before = time.monotonic_ns()
                        if nvtx:
                            nvtx.end_range(range_id)
                        pop_after = time.monotonic_ns()
                        calls.append(
                            dict(
                                start=started,
                                end=time.monotonic(),
                                req_id=req_id,
                                marker=label,
                                marker_before_ns=push_before,
                                marker_after_ns=push_after,
                                marker_pop_before_ns=pop_before,
                                marker_pop_after_ns=pop_after,
                                cpu_ns=time.process_time_ns() - cpu,
                                engine_cpu_ns=time.clock_gettime_ns(clock) - engine_cpu,
                            )
                        )

                yield metered

        client.session = session
        return client

    try:
        openai_chat.engine_events = events
        lerobot.LeRobotEngine.act = act
        if robot and not job.get("dummy"):
            import torch

            torch.manual_seed(job["seed"])
        count = 2 if condition in ("A1", "P1") else 1
        partitioned = condition.startswith("P")
        with ExitStack() as stack:
            manager = stack.enter_context(
                Mps(
                    "mps-partitioned" if partitioned else "timeslice",
                    count,
                    Path(job["mps_dir"]),
                    tuple([10] * count) if partitioned else None,
                )
            )
            meta["mps"] = manager.describe()
            engines, clients, inputs = [], [], []
            for tenant in range(count):
                directory = out / f"tenant-{tenant}"
                directory.mkdir()
                local = (
                    replace(
                        cfg, llama_server=replace(cfg.llama_server, port=job["base_port"] + tenant)
                    )
                    if not robot
                    else cfg
                )
                client = serving.make_client(selection, local)
                env = manager.env(tenant)
                if not robot:
                    env |= {"LD_PRELOAD": str(REPO / "build/campaign/sm-report.so")}
                engine = serving.make_engine(selection, local, directory, None, env, cell)
                stack.enter_context(engine)
                for pid in engine.pids():
                    register(pid, f"engine-{tenant}")
                engine.prepare_cell(cell)
                if robot:
                    prepared = stack_b_inputs(engine, client, local, cell)
                    if not job.get("dummy") and prepared.quant != "bfloat16":
                        raise RuntimeError(f"Expected BF16 checkpoint, got {prepared.quant}")
                    decoded = []
                    for input_id, (observation, task) in zip(
                        prepared.ids, prepared.bodies, strict=True
                    ):
                        digest = hashlib.sha256(task.encode())
                        for key, value in sorted(observation.items()):
                            digest.update(key.encode())
                            digest.update(str(value.shape).encode())
                            digest.update(str(value.dtype).encode())
                            digest.update(value.tobytes())
                        decoded.append(dict(input_id=input_id, sha256=digest.hexdigest()))
                    write(directory / "decoded-inputs.json", decoded)
                else:
                    tiles, source = load_tiles(local.tiles)
                    if source == "synthetic":
                        raise RuntimeError("Real tiles required")
                    prepared = stack_a_inputs(client, local, tiles)
                engines.append(engine)
                inputs.append(prepared)
                runs.append(MailboxRun())
                meta["tenants"].append(
                    dict(
                        pid=sorted(engine.pids()),
                        engine=engine.describe(),
                        inputs=prepared.manifest,
                        input_ids=prepared.ids,
                        config=asdict(local),
                        calls=[],
                    )
                )
                clients.append(meter(client, engine, tenant))
                if not robot and not job.get("dummy"):
                    log = (directory / "llama-server.log").read_text()
                    readings = re.findall(r"CAMPAIGN_SM pid=(\d+) device=0 sms=(\d+)", log)
                    expected = 10 if partitioned else 20
                    meta["tenants"][tenant]["sm_readings"] = readings
                    if not readings or any(int(sms) != expected for _, sms in readings):
                        raise RuntimeError(f"Server context SM verification failed: {readings}")
                write(out / "manifest.json", meta)
            load = None
            if condition in ("BC", "BM", "K24", "K28") and not job.get("dummy"):
                ready = out / "load-ready.json"
                binary = REPO / "build/campaign" / ("cpu-load" if robot else "gpu-load")
                args_load = (
                    [
                        str(binary),
                        "memory" if condition == "BM" else "compute",
                        str(ready),
                        *map(str, job["load_cpus"]),
                    ]
                    if robot
                    else [str(binary), condition[1:], str(ready)]
                )
                log = stack.enter_context((out / "load.jsonl").open("w"))
                errors = stack.enter_context((out / "load.stderr").open("w"))
                load = subprocess.Popen(args_load, stdout=log, stderr=errors)
                processes.append(load)
                register(load.pid, "load")
                # Cleanup must precede closing its log files.
                stack.callback(stop, load)
                meta["load"] = dict(
                    command=args_load, sha256=sha(binary), ready=wait_ready(load, ready)
                )
            barrier = Barrier(count, 0.1 if job.get("smoke") else 20)
            original_barrier = barrier

            async def release():
                # Barrier readiness is advanced only after all warmups complete.
                original_barrier.ready += 1
                if original_barrier.ready == count:
                    capture_start()
                    original_barrier.start = time.monotonic() + (0.1 if job.get("smoke") else 20)
                    original_barrier.event.set()
                await original_barrier.event.wait()
                return original_barrier.start

            async def collect():
                tasks = [
                    asyncio.create_task(
                        controller.measure(
                            engine, client, cfg, cell, prepared, run, None, release_barrier=release
                        )
                    )
                    for engine, client, prepared, run in zip(
                        engines, clients, inputs, runs, strict=True
                    )
                ]
                try:
                    await asyncio.gather(*tasks)
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

            try:
                asyncio.run(collect())
            finally:
                capture_stop()
            meta["first_release"] = barrier.start
            for tenant, run in enumerate(runs):
                expected = cell.frames
                complete = (
                    len(run.control_ticks) == expected
                    if robot
                    else run.frames_emitted == expected and len(run.records) == expected
                )
                meta["tenants"][tenant]["complete"] = complete
                if not complete:
                    raise RuntimeError("Incomplete controller outcomes")
            if load is not None and load.poll() is not None:
                raise RuntimeError("Load exited during collection")
            meta["complete"] = True
    except BaseException as exc:
        meta.update(complete=False, error=repr(exc), interrupted=interrupted)
        raise
    finally:
        openai_chat.engine_events, lerobot.LeRobotEngine.act = old_events, old_act
        for tenant, run in enumerate(runs):
            directory = out / f"tenant-{tenant}"
            (directory / "records.jsonl").write_text(
                "".join(json.dumps(asdict(r)) + "\n" for r in run.records)
            )
            write(directory / "control_ticks.json", run.control_ticks)
            write(directory / "emitter_faults.json", [asdict(f) for f in run.emitter_faults])
        write(out / "native_calls.json", native)
        write(out / "policy_calls.json", policies)
        write(out / "manifest.json", meta)


if __name__ == "__main__":
    main()
