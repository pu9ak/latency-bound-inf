"""Run the cells of a config: one model, one fixed-rate frame stream, one log per cell.

    uv run python -m harness.controller configs/stack_a.toml [--cells alone-T20 ...]
                                        [--engine llama|lerobot|dummy] [--max-minutes N]
                                        [--check] [--runs-dir DIR]

The config names its stack (harness.config). Stack A sends image tiles to a
VLM (engine `llama`, Stack A's default). Stack B sends observations to a
LeRobot policy in this process (engine `lerobot`, Stack B's default), so it
runs with the LeRobot environment's Python:

    /data/projects/pulak/envs/lerobot/bin/python -m harness.controller configs/stack_b.toml

`--engine dummy` sleeps instead of inferring, for either stack, without a GPU.

Before any cell starts, the controller checks every selected cell's MPS
partition sizes against the GPU (harness.mps.check_partition_sizes), so a bad
size cannot fail hours into an overnight run. A size that is not a whole number
of SM chunks is a config error: nothing runs. A size this GPU cannot hold at
this boot (e.g. 20 SMs on a 12-SM boot) skips that cell, like a busy GPU does:
the cell still gets a directory, with a manifest that says `"skipped":
"does_not_fit"` and records the GPU as MPS reported it. A cell whose own daemon
finds the same at its start is skipped the same way.
It also builds every tenant's llama-server settings for each selected cell
(harness.tenancy.server_config_problems), starting no server; a cell whose
settings cannot be built is a config error.
`--check` runs only these checks (and the config load) and exits with the status
a run would: 0 if every cell would start, 3 if some would be skipped, 1 on a
config error. Run it on the Thor before leaving a matrix overnight:

    uv run python -m harness.controller configs/space_multitenancy.toml --cells s4-n1-6sm --check

For each cell the controller first samples total GPU load (harness/preflight.py).
While it is over the cell's limit the controller waits, up to preflight_wait_s;
if the GPU stays busy the cell is skipped before its first frame and the next
cell runs. Otherwise it starts the samplers, the other tenants and the engine,
sends the warm-up frames back to back, waits one frame period (at least
start_delay_s) so the first frame follows the same idle gap as the rest, runs
the emitter through the mailbox for the cell's frames, stops everything, and
writes manifest.json, records.jsonl, power.csv, gpu_util.csv, tegrastats.log
and preflight.csv into runs/<cell id>-<timestamp>/ (under the config's runs_dir,
or --runs-dir to group cells, as harness.sweep does).
The cell directory holds only what was measured; the summary printed at the end
is computed and not saved.

Exit status: 0 if every selected cell ran; 3 if the run finished but skipped
cells (GPU busy, no time left before --max-minutes, or an MPS partition this
GPU cannot hold), so a wrapper can rerun
just those; 1 if the run stopped on an error; 2 for a usage error (argparse).

Power modes and co-runners are later extensions. The config loader refuses a
cell that asks for either, so a run never silently lacks what it was meant to have.

The engine (the server: start, readiness, endpoint, shutdown) and the client
(request bodies, the transport session, reply timing) are chosen separately, in
the config's [serving] table or with --engine (harness/serving.py). A pair that
cannot talk is refused before the check, so no server starts for it. The
feeder, mailbox and records are the same for every pair.

A cell can also put other VLM tenants on the GPU (harness/tenancy.py), each in
its own container, sharing the GPU by time-slicing or MPS. The measured tenant
runs on the host or in a container of its own (the cell's `placement`).
"""

import argparse
import asyncio
import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from harness import config as config_module
from harness import mps
from harness.action_queue import ActionQueue, run_control
from harness.analysis import stop_reason
from harness.config import CellConfig, Config
from harness.device import (
    POWER_CSV,
    DeviceSampler,
    GpuUtilization,
    ProcessSampler,
    Tegrastats,
    device_snapshot,
    power_mode,
)
from harness.engines.base import NO_REPLY, RequestClient, ServingEngine
from harness.engines.dummy import DummyEngine
from harness.engines.lerobot import LeRobotEngine
from harness.feeder import MailboxRun, run_mailbox
from harness.mailbox import Frame
from harness.preflight import GpuBusy, PreflightFailed, require, wait_for_quiet_gpu
from harness.records import RequestRecord, write_records
from harness.replay import load_so100
from harness.report import report
from harness.runner import harness_commit
from harness.serving import (
    ENGINES,
    IncompatibleSelection,
    Selection,
    make_client,
    make_engine,
    select,
)
from harness.synthetic import synthetic_observation
from harness.tenancy import Tenants, container_name, server_config_problems
from harness.tiles import Tile, load_tiles

ENGINE_START_ALLOWANCE_S = 120  # model load, counted against --max-minutes
EXIT_SKIPPED = 3  # the run finished, but some selected cells did not run


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class Inputs:
    """What a cell sends, prepared before timing starts. Frame i sends bodies[i % n]."""

    ids: list[str]  # each record's tile_id: a tile file name, or synthetic-<seed>
    bodies: list[object]
    model: str  # every record's `model` and `quant`
    quant: str
    manifest: dict  # what the inputs were, for the cell's manifest


def stack_a_inputs(client: RequestClient, config: Config, tiles: list[Tile]) -> Inputs:
    """Tiles encoded as request bodies, with the prompt the config gives."""
    model = config.model
    bodies = [client.prepare(t.png, model.prompt, model.max_tokens) for t in tiles]
    return Inputs([t.tile_id for t in tiles], bodies, model.name, model.quant, {})


def stack_b_inputs(
    engine: ServingEngine, client: RequestClient, config: Config, cell: CellConfig
) -> Inputs:
    """Prepare recorded observations or a seeded synthetic regression pool.

    The loaded policy says the shapes. The dummy engine loads none, so it uses
    the shapes the config declares (none, if it declares none).
    """
    settings = config.policies[cell.policy]
    observations = config.observations
    manifest = {}
    if isinstance(engine, LeRobotEngine):
        cameras, state_dim, quant = engine.camera_shapes(), engine.state_dim(), engine.quant()
        manifest["lerobot_version"] = engine.version
    else:
        cameras, state_dim, quant = settings.cameras or {}, settings.state_dim or 0, "n/a"
    if observations.source == "so100":
        ids, rows, replay = load_so100(cell.control.episode, cell.frames)
        if state_dim != 6 or not set(replay["views"]).issubset(cameras):
            raise ValueError("SO-100 needs a six-dimensional state and camera1/camera2 inputs")
        bodies = [client.prepare_observation(obs, task) for obs, task in rows]
        return Inputs(ids, bodies, settings.checkpoint, quant, manifest | replay)
    seeds = range(observations.first_seed, observations.first_seed + observations.pool_size)
    bodies = [
        client.prepare_observation(
            synthetic_observation(seed, cameras, state_dim), observations.task
        )
        for seed in seeds
    ]
    manifest |= {
        "camera_shapes": {key: list(shape) for key, shape in cameras.items()},
        "state_dim": state_dim,
    }
    return Inputs(
        [f"synthetic-{seed}" for seed in seeds], bodies, settings.checkpoint, quant, manifest
    )


async def measure(
    engine: ServingEngine,
    client: RequestClient,
    config: Config,
    cell: CellConfig,
    inputs: Inputs,
    run: MailboxRun,
    stop_at: float | None,
) -> None:
    """Warm up, then feed the cell's frames through the mailbox. Fills `run` in place.

    Every body is prepared before the first send (`inputs`), and one client
    session carries the warm-up and the measured frames.
    """
    bodies = inputs.bodies
    static = {
        "engine": f"{engine.name}@{engine.version[:7]}",
        "model": inputs.model,
        "quant": inputs.quant,
        "power_mode": power_mode(),
    }

    if cell.control and isinstance(engine, DummyEngine):
        engine.prepare_actions(cell.control.chunk, cell.control.dim)
    async with client.session(engine.endpoint) as send:
        for i in range(config.harness.warmup_frames):
            await send(bodies[i % len(bodies)])

        async def send_frame(
            frame: Frame, tick: int | None = None, queue: ActionQueue | None = None
        ) -> RequestRecord:
            index = frame.frame_id if tick is None else tick
            if (
                config.observations is not None
                and config.observations.source == "so100"
                and index >= len(bodies)
            ):
                raise ValueError(f"SO-100 episode exhausted at index {index}")
            usable = None
            reply = NO_REPLY
            t_send = time.monotonic()
            try:
                reply = await send(bodies[index % len(bodies)])
                error = None
                if config.stack == "A":
                    label = reply.text.strip()
                    if not label or (config.model.labels and label not in config.model.labels):
                        error = f"invalid label: {reply.text!r}"
                    elif (
                        reply.n_output_tokens is not None
                        and not 0 < reply.n_output_tokens <= config.model.max_tokens
                    ):
                        error = "invalid output token count"
                if error is None and reply.t_last_token is None:
                    error = "missing reply timestamp"
                if queue is not None and error is None:
                    if reply.n_actions != queue.chunk:
                        raise ValueError("wrong action count")
                    usable = queue.install(reply.actions, tick, frame.t_scheduled, frame.frame_id)
                elif error is None:
                    if config.stack == "B":
                        if reply.n_actions is not None and reply.n_actions <= 0:
                            raise ValueError("invalid action count")
                        if reply.actions is not None:
                            values = np.asarray(reply.actions)
                            if (
                                values.ndim != 2
                                or values.shape[0] == 0
                                or values.shape[1] == 0
                                or values.dtype.kind not in "fiu"
                            ):
                                raise ValueError("expected a numeric 2D action chunk")
                            if not np.isfinite(values).all():
                                raise ValueError("non-finite action")
                            if reply.n_actions is not None and values.shape[0] != reply.n_actions:
                                raise ValueError("action count mismatch")
                    usable = time.monotonic()
            except Exception as exc:  # noqa: BLE001 - a failed request is a data point
                error = repr(exc)
            return RequestRecord(
                req_id=frame.frame_id,
                t_arrival=frame.t_obs,
                t_send=t_send,
                t_first_token=reply.t_first_token,
                t_last_token=reply.t_last_token,
                deadline=frame.deadline,
                n_prompt_tokens=reply.n_prompt_tokens,
                n_output_tokens=reply.n_output_tokens,
                output_text=reply.text,
                engine_prompt_ms=reply.engine_prompt_ms,
                engine_decode_ms=reply.engine_decode_ms,
                t_usable=usable,
                control_tick=tick,
                timing="scheduled",
                error=error,
                n_actions=reply.n_actions,
                engine_stages_ms=reply.engine_stages_ms,
                tile_id=frame.tile_id,
                t_scheduled=frame.t_scheduled,
                **static,
            )

        if cell.control:
            await run_control(
                run,
                send_frame,
                inputs.ids,
                cell,
                start_wait_s(config, cell),
                stop_at,
                config.harness.emitter_max_late_fraction,
            )
            return
        await run_mailbox(
            send_frame,
            period_s=cell.cadence_s,
            n_frames=cell.frames,
            tile_ids=inputs.ids,
            overwritten_fields=static,
            start_delay_s=start_wait_s(config, cell),
            max_late_fraction=config.harness.emitter_max_late_fraction,
            stop_at=stop_at,
            run=run,
            deadline_s=cell.deadline_after_s,
        )


def run_cell(
    config: Config,
    cell: CellConfig,
    serving: Selection,
    stop_at: float | None,
    model_hash: str | None,
    does_not_fit: dict | None = None,
) -> Path:
    """Run one cell into its own directory.

    `does_not_fit` is the pre-run check's finding for a cell this GPU cannot hold
    (check_cells): the cell is then skipped at once, and its manifest says why.
    A cell skipped here (GPU busy, or partitions that do not fit) raises GpuBusy
    or mps.DoesNotFit after writing its manifest.
    """
    cell_dir = config.harness.runs_dir / f"{cell.id}-{datetime.now():%Y%m%d-%H%M%S}"
    cell_dir.mkdir(parents=True)
    mode_before = power_mode()
    engine_kind = serving.engine
    client = make_client(serving, config)

    manifest = {
        "cell_id": cell.id,
        "timing": "scheduled",
        "stack": config.stack,
        "config_path": str(config.path),
        "config_sha256": config.sha256,
        # The whole file as loaded, so the run can be repeated even if the file changes later.
        "config_text": config.text,
        "harness_commit": harness_commit(),
        "engine_kind": engine_kind,
        "serving": serving.describe(),
        "client": client.describe(),
    }
    if config.stack == "A":
        tiles, tile_source = load_tiles(config.tiles)
        manifest |= {
            "model": config.model.name,
            "quant": config.model.quant,
            "model_file_sha256": model_hash,
            "prompt": config.model.prompt,
            "max_tokens": config.model.max_tokens,
            "labels": list(config.model.labels),
            "tiles": tile_source,
            "n_tiles": len(tiles),
        }
    else:
        policy = config.policies[cell.policy]
        manifest |= {
            "policy": asdict(policy),
            "model": policy.checkpoint,
            "observations": asdict(config.observations),
            "task": config.observations.task,
        }
    manifest |= {
        "cadence_s": cell.cadence_s,
        "deadline_s": cell.deadline_after_s,
        "co_runner": cell.co_runner,
        "power_mode_requested": cell.power_mode,
        "power_mode_before": mode_before,
        "power_mode_during": mode_before,  # the controller cannot change it yet
        "warmup_frames": config.harness.warmup_frames,
        "frames_requested": cell.frames,
        "wall_start": datetime.now().astimezone().isoformat(timespec="seconds"),
        "device": device_snapshot(),
    }
    if engine_kind == "dummy":
        manifest["dummy"] = asdict(config.dummy)  # gate 1 replays these draws
    manifest["start_wait_s"] = start_wait_s(config, cell)
    sampler = DeviceSampler(
        config.harness.sampler_interval_s, config.harness.memory_clock_interval_s
    )
    manifest["sensors"] = sampler.sensors
    tenants = Tenants(config, cell, cell_dir)
    tenant0_container = container_name(cell, 0) if cell.placement == "container" else None
    processes = None
    run = MailboxRun()
    try:
        if does_not_fit is not None:  # found before the run: no preflight, no tenant
            raise mps.DoesNotFit(does_not_fit["why"])
        # Before the samplers, the tenant and any co-runner: is the GPU idle enough?
        preflight = wait_for_quiet_gpu(
            config.harness.gpu_load_limit_pct,
            config.harness.preflight_window_s,
            config.harness.preflight_wait_s,
            allow_unmeasured=engine_kind == "dummy",
            run_s=cell_run_s(config, cell),
            stop_at=stop_at,
            on_attempt=lambda p: print(f"{cell.id}: preflight {p.verdict}: {p.message()}"),
        )
        manifest["preflight"] = preflight.manifest()
        preflight.write_csv(cell_dir / "preflight.csv")
        require(preflight)
        with Tegrastats(cell_dir / "tegrastats.log"), GpuUtilization(cell_dir / "gpu_util.csv"):
            with sampler, tenants:
                manifest["tenancy"] = tenants.describe()
                engine = make_engine(
                    serving, config, cell_dir, tenant0_container, tenants.tenant0_env(), cell
                )
                with engine:
                    manifest["engine"] = engine.describe()  # name, version and settings
                    # Left out of every record's co_tenants: the measured tenant's own processes.
                    manifest["co_tenants_excluded_pids"] = sorted(engine.pids())
                    if config.stack == "A":
                        inputs = stack_a_inputs(client, config, tiles)
                    else:
                        inputs = stack_b_inputs(engine, client, config, cell)
                        manifest |= {"quant": inputs.quant, "inputs": inputs.manifest}
                    with ProcessSampler(engine.pids()) as processes:
                        asyncio.run(measure(engine, client, config, cell, inputs, run, stop_at))
    except GpuBusy:
        manifest["skipped"] = "gpu_busy"  # no tenant started, no frame sent
        raise
    except mps.DoesNotFit as exc:  # this boot's GPU has too few SMs for the cell's partitions
        manifest["skipped"] = "does_not_fit"  # no tenant started, no frame sent
        manifest["tenancy"] = tenants.describe()  # what the cell asked for: sharing, sizes
        # The GPU as MPS saw it: from the pre-run check, or from this cell's own daemon.
        manifest["does_not_fit"] = does_not_fit or {
            "why": str(exc),
            "gpu_sms": tenants.mps.gpu_sms,
            "sms_per_chunk": tenants.mps.sms_per_chunk,
            "lspart": tenants.mps.lspart,
        }
        raise
    except BaseException as exc:
        manifest["aborted"] = repr(exc)
        raise
    finally:
        manifest["wall_end"] = datetime.now().astimezone().isoformat(timespec="seconds")
        if cell.control:
            manifest["control"] = asdict(cell.control)
            manifest["control_ticks"] = run.control_ticks
            manifest["ticks_requested"] = cell.frames
            manifest["frames_requested"] = run.frames_emitted  # refill count is event-driven
        completed = len(run.control_ticks) if cell.control else len(run.records)
        manifest["complete"] = (
            completed == cell.frames
            and "aborted" not in manifest
            and len(run.records) == run.frames_emitted
        )
        if "skipped" not in manifest:  # a skipped cell measured nothing, so it has no stop
            manifest["stop_reason"] = stop_reason(manifest)
        if processes is not None:
            processes.attach(run.records, manifest)
        manifest |= run.frame_counts()
        manifest["emitter_faults"] = [
            {"frame_id": f.frame_id, "late_s": round(f.late_s, 6)} for f in run.emitter_faults
        ]
        manifest["power_mode_after"] = power_mode()
        write_records(cell_dir / "records.jsonl", run.records)
        manifest["sensor_read_failures"] = sampler.read_failures
        sampler.write_csv(cell_dir / POWER_CSV)
        (cell_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    if run.records:
        print(json.dumps(report(cell_dir), indent=2))
    print(f"cell directory: {cell_dir}")
    return cell_dir


def start_wait_s(config: Config, cell: CellConfig) -> float:
    """Idle time between the last warm-up frame and the first measured frame.

    Warm-up frames go back to back, which leaves the GPU clock high. Waiting at
    least one period gives the first frame the same idle gap as every later one,
    so it does not start on a warmer GPU than the rest.
    """
    return max(config.harness.start_delay_s, cell.cadence_s)


def cell_run_s(config: Config, cell: CellConfig) -> float:
    """How long a cell takes once its preflight has passed."""
    frames_s = (config.harness.warmup_frames + cell.frames) * cell.cadence_s
    return ENGINE_START_ALLOWANCE_S + start_wait_s(config, cell) + frames_s


def cell_estimate_s(config: Config, cell: CellConfig) -> float:
    """How long a cell takes if the GPU is quiet at the first preflight attempt.

    preflight_wait_s is left out on purpose: counting the whole wait would skip
    cells that fit when the GPU is quiet, which is the usual case. The wait
    itself never starts a retry that would leave the cell too little time
    before --max-minutes (harness.preflight.wait_for_quiet_gpu).
    """
    return config.harness.preflight_window_s + cell_run_s(config, cell)


def check_cells(
    config: Config, cells: list[CellConfig], engine: str, check_only: bool
) -> dict[str, dict]:
    """The cells this GPU cannot hold: why, and the GPU as MPS reported it (for the manifest).

    Exits before anything runs on a config error.
    """
    mps_dir = config.tenancy.mps_dir if config.tenancy else None
    result = mps.check_partition_sizes(cells, mps_dir, use_device=engine != "dummy")
    if engine == "llama" and config.llama_server is not None:  # make_engine checks a missing one
        result.problems.extend(server_config_problems(config, cells))
    if result.skipped:
        print(f"check: skipped: {result.skipped}")
    for cell_id, sizes in result.plans.items():
        print(f"check: {cell_id}: partitions of {list(sizes)} SMs on a {result.gpu_sms}-SM GPU")
    for cell_id, why in result.does_not_fit.items():
        print(f"check: {cell_id}: will be skipped, does not fit this GPU: {why}")
    for problem in result.problems:
        print(f"check: {problem}", file=sys.stderr)
    if result.problems:
        raise SystemExit(f"check: {len(result.problems)} problem(s); no cell was run")
    if check_only:
        will_run = len(cells) - len(result.does_not_fit)
        unchecked = " (device checks skipped)" if result.skipped else ""
        print(f"check: {will_run} of {len(cells)} cell(s) would run{unchecked}")
        raise SystemExit(EXIT_SKIPPED if result.does_not_fit else 0)
    gpu = {"gpu_sms": result.gpu_sms, "sms_per_chunk": result.sms_per_chunk}
    return {
        cell_id: {"why": why, **gpu, "lspart": result.lspart}
        for cell_id, why in result.does_not_fit.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument(
        "--engine",
        choices=list(ENGINES),
        help="replace the config's [serving] selection with this engine and its own client",
    )
    parser.add_argument("--cells", nargs="+", metavar="ID", help="cell ids to run (default all)")
    parser.add_argument(
        "--max-minutes",
        type=float,
        help="stop starting cells, and cut the running one short, after this long",
    )
    parser.add_argument("--check", action="store_true", help="check the cells, run none")
    parser.add_argument(
        "--runs-dir", type=Path, metavar="DIR", help="put cell directories here, not in runs_dir"
    )
    args = parser.parse_args()

    config = config_module.load(args.config)
    if args.runs_dir is not None:
        config = replace(config, harness=replace(config.harness, runs_dir=args.runs_dir))
    cells = [config.cell(i) for i in args.cells] if args.cells else config.cells
    if not cells:
        parser.error(f"{args.config} defines no cells")
    try:  # before the check and before any server: a pair that cannot talk never starts
        serving = select(config, args.engine)
    except IncompatibleSelection as exc:
        raise SystemExit(f"serving: {exc}") from None
    print(f"serving: engine {serving.engine}, client {serving.client} ({serving.protocol})")
    does_not_fit = check_cells(config, cells, serving.engine, args.check)

    stop_at = time.monotonic() + args.max_minutes * 60 if args.max_minutes else None
    model_hash = None
    if serving.engine == "llama" and config.llama_server is not None:
        model_hash = file_sha256(config.llama_server.model)

    skipped = []  # (cell id, why): a skipped cell does not stop the run
    for cell in cells:
        if cell.id not in does_not_fit and (
            stop_at is not None and time.monotonic() + cell_estimate_s(config, cell) > stop_at
        ):
            print(f"skipping {cell.id}: would exceed --max-minutes")
            skipped.append((cell.id, "would exceed --max-minutes"))
            continue
        try:
            run_cell(config, cell, serving, stop_at, model_hash, does_not_fit.get(cell.id))
        except GpuBusy as exc:  # anything else stops the run
            print(f"skipping {cell.id} before its first frame: {exc}")
            skipped.append((cell.id, f"GPU busy: {exc}"))
        except mps.DoesNotFit as exc:  # the SM count of this boot; another boot may fit
            print(f"skipping {cell.id} before its first frame: does not fit this GPU: {exc}")
            skipped.append((cell.id, f"does not fit this GPU: {exc}"))
        except PreflightFailed as exc:  # a setup problem, not a crash: no traceback
            raise SystemExit(f"stopped before the first frame of {cell.id}: {exc}") from None
    if skipped:
        lines = [f"  {cell_id}: {why}" for cell_id, why in skipped]
        print("\n".join([f"{len(skipped)} cell(s) skipped:", *lines]), file=sys.stderr)
        raise SystemExit(EXIT_SKIPPED)


if __name__ == "__main__":
    main()
