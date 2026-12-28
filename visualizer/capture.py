"""Profile a few served frames with nsys and save them as a bundle.

    uv run python -m visualizer.capture CONFIG --name alone [--frames 5] [--period 3]
        [--cell CELL_ID]             neighbours and GPU sharing from that cell of CONFIG
        [--server-arg=--flash-attn=off ...]
        [--notes "why this capture"]
        [--cuda-trace auto|hardware|software]
        [--deadline SECONDS]         D for this capture, from request send
        [--engine NAME]              replace the config's [serving] engine
        [--python PATH]              interpreter for an in-process engine's worker

The serving stack comes from the config's [serving] table (harness.serving), as in
the controller, so any engine the harness has can be captured:

- an engine that is its own server process (llama): the server runs under
  `nsys launch` and capture sends the frames;
- an engine that runs in the client's process (lerobot, Stack B policies): capture
  starts visualizer.capture_worker under `nsys launch`, with `--python` (the stack's
  own environment, e.g. /data/projects/pulak/envs/lerobot/bin/python). The worker
  loads the engine and sends the frames; the CUDA work is in that process. These
  need --cell (the cell names the policy).

Before anything starts, total GPU load is sampled for the config's
preflight_window_s. If any sample is above gpu_load_limit_pct the capture stops
with exit status 3 and says so: it never traces a busy GPU and never skips quietly.

The measured server runs on the host under `nsys launch`, so model loading and
warm-up frames are not traced; tracing starts just before the first measured
frame and stops after the last. Neighbours, if the cell has any, run in their
own containers exactly as in a cell (harness/tenancy.py) and are not traced.
Every frame sends the same tile, so frames are comparable.

Writes <profiles dir>/<YYYYmmdd-HHMMSS>-<name>/ with profile.nsys-rep,
profile.sqlite, frames.jsonl, meta.json, server.log and bundle.json.
GPU metrics (SM activity, DRAM bandwidth over time) need root: pass
--gpu-metrics and run under sudo.

Under MPS (cells with sharing = "mps" or "mps-partitioned") the CUDA trace is
the software one; see cuda_trace_args. GPU context switches (save and restore of
the traced process's context) are recorded too; they need no root on the Thor.
"""

import argparse
import asyncio
import json
import os
import pwd
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import httpx

from harness import config as config_module
from harness import gpuq
from harness.config import CellConfig
from harness.device import (
    GPU_CLOCK_FILE,
    DeviceSampler,
    GpuUtilization,
    device_snapshot,
    harness_commit,
    stop_process,
)
from harness.engines.llama_server import server_command, wait_until_healthy
from harness.engines.openai_chat import OpenAIChatClient
from harness.preflight import BUSY, PASS, check_gpu_load
from harness.serving import select
from harness.tenancy import Tenants, server_config
from harness.tiles import load_tiles
from visualizer import bundle as bundle_module

PROFILES_DIR = Path("/data/projects/rohan/profiles")
REPO = Path(__file__).resolve().parents[1]
SERVER_ENGINES = {"llama"}  # engines whose own server process is traced
WORKER_TIMEOUT_S = 1200  # engine load and warm-up on a busy Thor can take minutes
NCU = Path("/opt/nvidia/nsight-compute/2026.1.1/ncu")
# Nsight Compute modes (#19 Step 3). "cold": kernel replay, caches flushed before every pass,
# full section set: the kernel's own hit rates, stalls and bytes (E1, E2). "warm": application
# replay without cache flushes, so each pass sees the L2 that the frame's earlier kernels and
# the neighbours left behind (E4). Few metrics in "warm": every pass reruns the whole frame.
NCU_MODES = {
    "cold": ["--replay-mode", "kernel", "--cache-control", "all", "--set", "full"],
    "warm": [
        "--replay-mode", "application", "--cache-control", "none",
        "--section", "WarpStateStats", "--section", "LaunchStats",
        "--metrics", ",".join([
            "gpu__time_duration.sum", "gpc__cycles_elapsed.avg.per_second",
            "lts__t_sector_hit_rate.pct", "lts__t_sectors.sum", "lts__t_sectors_lookup_miss.sum",
            "l1tex__t_sector_hit_rate.pct",
            "smsp__average_warp_latency_per_inst_issued.ratio",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
        ]),
    ],
}  # fmt: skip


def nsys(*args: str) -> str:
    result = subprocess.run(["nsys", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"nsys {' '.join(args)} failed:\n{result.stdout}{result.stderr}")
    return result.stdout


class TraceRefused(ValueError):
    """A CUDA trace that records no kernels for this cell: a usage error."""


class GpuBusy(RuntimeError):
    """Another job is using the GPU: the capture stops before it starts anything."""


def cuda_trace_args(sharing: str, kind: str = "auto") -> tuple[list[str], str]:
    """nsys CUDA trace options for this sharing mode, and the trace kind for meta.json.

    kind "auto" picks the software trace under MPS and the hardware trace
    otherwise; "software" forces it everywhere, so a timeslice capture can be
    compared with an MPS one; "hardware" under MPS records no kernels and is refused.

    On the Thor nsys times kernels with the hardware trace by default, which does
    not support MPS clients. Under MPS it gives up on it only when the trace stops
    and records no kernels at all (seen 2026-11-30: no CUPTI_ACTIVITY_KIND_KERNEL
    table). Asking for the software trace from the start works under MPS. It costs
    a little more per kernel, so meta.json records which trace a capture used.
    """
    mps = sharing.startswith("mps")
    if kind == "hardware" and mps:
        raise TraceRefused(
            f"--cuda-trace hardware records no kernels under MPS (sharing = {sharing!r})"
        )
    if kind == "auto":
        kind = "software" if mps else "hardware"
    cuda = "cuda-sw" if kind == "software" else "cuda"
    return [f"--trace={cuda},nvtx", "--cuda-graph-trace=node"], kind


def run_as_args(euid: int | None = None) -> list[str]:
    """Keep the traced server root when the capture runs under sudo.

    Under sudo, nsys starts the target as the invoking user (it follows SUDO_UID),
    but the MPS daemon and the neighbours run as root. MPS serves one user at a
    time, so tenant 0 then waits forever for the root server to go away (seen
    2026-12-17: "Server ... has 5 active worker threads. Server will not shutdown").
    """
    return ["--run-as=root"] if (os.geteuid() if euid is None else euid) == 0 else []


def collection_args(
    gpu_metrics: bool, soc_metrics: bool = False, os_scheduler: bool = False
) -> list[str]:
    """Options for `nsys start`: `nsys launch` refuses these (they are collection options).

    GPU context switches need no root on the Thor; GPU and SoC metrics do
    (ERR_NVGPUCTRPERM). On the Thor the GPU metric set has no DRAM or L2 counter;
    the SoC set t264 has DRAM read and write throughput by source (GPU, CPU, total),
    measured at the memory controller: device scope, every process.
    """
    args = ["--gpuctxsw=true"]
    if gpu_metrics:
        args.append("--gpu-metrics-devices=all")
    if soc_metrics:
        args += ["--soc-metrics=true", "--soc-metrics-set=t264"]
    if os_scheduler:  # OS thread switches of the traced process tree (#17 scheduler records)
        args.append("--cpuctxsw=process-tree")
    return args


def nsys_environment() -> None:
    """Set up this process's environment so every nsys call of the capture works.

    Symbols: Ubuntu sets DEBUGINFOD_URLS=https://debuginfod.ubuntu.com, and nsys
    asks it for the symbols of every library in the trace when it writes the
    report. From the Thor that server does not answer, and nsys waits for it with
    no time limit: the traced run ends but the report is never written (seen
    2026-12-17; "Press Ctrl-C to stop symbol files downloading"). An empty value
    turns the download off; symbols come from the local files.

    Temporary files: nsys keeps its session files under $TMPDIR/nvidia/nsight_systems;
    on the Thor /tmp/nvidia belongs to root, so every user but the first fails there.
    All nsys calls of one capture inherit the same TMPDIR, so they find the session.
    """
    os.environ["DEBUGINFOD_URLS"] = ""
    base = Path(os.environ.get("TMPDIR", "/tmp")) / "nvidia"
    existing = next((p for p in (base / "nsight_systems", base) if p.exists()), None)
    if existing is not None and not os.access(existing, os.W_OK):
        private = Path.home() / ".cache" / "lbi-nsys-tmp"
        private.mkdir(parents=True, exist_ok=True)
        os.environ["TMPDIR"] = str(private)


def shutdown_session(session: str, process: subprocess.Popen, wait_s: float) -> None:
    """End an nsys session and its traced process, whatever state they are in: nsys can hang."""
    try:
        subprocess.run(
            ["nsys", "shutdown", f"--session={session}", "--kill=sigterm"],
            capture_output=True,
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        pass  # the process is still waited for, then stopped, below
    try:
        process.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        stop_process(process, timeout_s=5)


async def send_frames(url: str, body: bytes, n: int, period_s: float) -> list[dict]:
    """n requests, one every period_s (or back to back if 0). One dict per frame."""
    rows = []
    async with OpenAIChatClient(request_timeout_s=600).session(url) as send:
        start = time.monotonic()
        for i in range(n):
            await asyncio.sleep(max(0.0, start + i * period_s - time.monotonic()))
            t_send = time.monotonic()
            reply = await send(body)
            rows.append(
                {
                    "i": i,
                    "t_send_monotonic_s": t_send,
                    "t_done_monotonic_s": reply.t_last_token,
                    "latency_ms": (reply.t_last_token - t_send) * 1e3,
                    "prompt_ms": reply.engine_prompt_ms,
                    "n_prompt_tokens": reply.n_prompt_tokens,
                    "text": reply.text,
                }
            )
    return rows


def gpu_clock_limits() -> dict:
    """The GPU clock governor and its limits. Anyone with root can pin the clock for the
    whole Thor (jetson_clocks, or a labmate's DVFS sweep: 315 MHz on 2026-12-18), so the
    current clock alone does not say whether this capture ran at the usual speed."""
    out = {}
    for key in ("governor", "min_freq", "max_freq", "cur_freq"):
        try:
            value = (GPU_CLOCK_FILE.parent / key).read_text().strip()
        except OSError:
            value = None
        out[key] = value if key == "governor" or value is None else int(value) / 1e6
    return out


def gpu_apps() -> list[dict]:
    """Every process on the GPU and the memory it holds (nvidia-smi), while the tenants run."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=30,
    )  # fmt: skip
    apps = []
    for line in result.stdout.strip().splitlines():
        pid, name, memory = (x.strip() for x in line.split(",", 2))
        apps.append({"pid": int(pid), "process": name, "used_memory": memory})
    return apps


def gpu_clock_mhz() -> float | None:
    try:
        return int(GPU_CLOCK_FILE.read_text()) / 1e6
    except (OSError, ValueError):
        return None


class ClockSampler:
    """Reads the GPU clock every interval_s while the trace runs and writes gpu_clock.csv
    (CLOCK_MONOTONIC seconds, MHz). The governor can lower the clock the moment the GPU
    goes idle, so one reading before and after does not show the clock during the frames;
    the frames carry the same monotonic times."""

    def __init__(self, path: Path, interval_s: float = 0.02):
        self.path, self.interval_s = path, interval_s
        self.rows: list[tuple[float, float | None]] = []
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self) -> None:
        while not self.done.is_set():
            self.rows.append((time.monotonic(), gpu_clock_mhz()))
            self.done.wait(self.interval_s)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.done.set()
        self.thread.join()
        lines = ["t_monotonic_s,gpu_clock_mhz\n"]
        lines += [f"{t:.6f},{'' if mhz is None else f'{mhz:g}'}\n" for t, mhz in self.rows]
        self.path.write_text("".join(lines))


SAMPLERS: dict[str, ClockSampler] = {}


DEVICE: dict[str, tuple] = {}  # session -> harness samplers (--device-samples)


def start_tracing(args, session: str, bundle_dir: Path, meta: dict) -> None:
    if args.device_samples:  # the harness's own samplers; their GPU clock replaces ClockSampler
        sampler = DeviceSampler(interval_s=0.01, memory_clock_interval_s=0.1)
        util = GpuUtilization(bundle_dir / "gpu_util.csv")
        sampler.__enter__(), util.__enter__()
        DEVICE[session] = (sampler, util, bundle_dir)
        meta["device_samples"] = {
            "run_id": bundle_dir.name, "clock": "CLOCK_MONOTONIC",
            "producer": "harness.device (DeviceSampler, GpuUtilization)",
            "files": ["power.csv", "gpu_util.csv"], "interval_s": 0.01,
            "memory_clock_interval_s": 0.1, "sensors": sampler.sensors,
        }  # fmt: skip
    else:
        SAMPLERS[session] = ClockSampler(bundle_dir / "gpu_clock.csv")
        SAMPLERS[session].start()
    meta["gpu_clock_mhz_before"] = gpu_clock_mhz()
    meta["gpu_clock_limits_before"] = gpu_clock_limits()
    collect = collection_args(args.gpu_metrics, args.soc_metrics, args.os_scheduler)
    nsys("start", f"--session={session}", *collect, f"--output={bundle_dir / 'profile'}")
    if args.soc_metrics:
        # nsys starts SoC sampling seconds after the trace (19 s on 2026-12-17): wait,
        # so every traced frame has DRAM samples. The bundle checks coverage.
        time.sleep(args.soc_settle)


def stop_tracing(session: str, meta: dict) -> None:
    nsys("stop", f"--session={session}")
    if session in DEVICE:
        sampler, util, bundle_dir = DEVICE.pop(session)
        sampler.__exit__(None, None, None), util.__exit__(None, None, None)
        sampler.write_csv(bundle_dir / "power.csv")
        meta["device_samples"]["read_failures"] = sampler.read_failures
        # one producer per measurement: the GPU clock lane comes from the harness sampler
        rows = [
            f"{s.t:.6f},{'' if s.gpu_mhz is None else f'{s.gpu_mhz:g}'}\n" for s in sampler.samples
        ]
        (bundle_dir / "gpu_clock.csv").write_text("t_monotonic_s,gpu_clock_mhz\n" + "".join(rows))
    else:
        SAMPLERS.pop(session).stop()
    meta["gpu_clock_mhz_after"] = gpu_clock_mhz()
    meta["gpu_clock_limits_after"] = gpu_clock_limits()


def trace_server(args, config, tenants, launch, session, bundle_dir, meta, tile) -> list[dict]:
    """Tenant 0 is a server process (llama-server): trace it, send frames from here."""
    server = server_config(config, config.llama_server.port, None, tenants.tenant0_env())
    body = OpenAIChatClient().prepare(tile.png, config.model.prompt, config.model.max_tokens)
    command = launch + server_command(server) + args.server_arg
    with (bundle_dir / "server.log").open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=os.environ | server.env
        )
        try:
            wait_until_healthy(server.url, process, bundle_dir / "server.log", timeout_s=180)
            asyncio.run(send_frames(server.url, body, args.warmup, 0))
            start_tracing(args, session, bundle_dir, meta)
            frames = asyncio.run(send_frames(server.url, body, args.frames, args.period))
            meta["gpu_apps"] = gpu_apps()  # memory per tenant (#19 E5), tenants still running
            stop_tracing(session, meta)
        finally:
            shutdown_session(session, process, wait_s=60)
    return frames


SERVICES = Path.home() / ".cache" / "frameglass" / "services"


def serve(args: argparse.Namespace) -> dict:
    """Start tenant 0's server once under `nsys launch` and leave it running (#43 step 5).

    nsys cannot attach to an arbitrary process on Linux, so a service that is to be captured
    later is started this way: `--attach NAME` then opens a collection on its session, as often
    as needed, and the service keeps running after each capture; `--stop NAME` ends it."""
    config = config_module.load(args.config)
    nsys_environment()
    SERVICES.mkdir(parents=True, exist_ok=True)
    session = f"lbi-svc-{args.serve}"
    trace, cuda_trace = cuda_trace_args("timeslice", args.cuda_trace)
    server = server_config(config, config.llama_server.port, None, {})
    launch = ["nsys", "launch", f"--session-new={session}", *trace, *run_as_args()]
    log = (SERVICES / f"{args.serve}.log").open("w")
    process = subprocess.Popen(
        launch + server_command(server) + args.server_arg, stdout=log, stderr=subprocess.STDOUT,
        env=os.environ | server.env, start_new_session=True,  # outlives this command
    )  # fmt: skip
    wait_until_healthy(server.url, process, SERVICES / f"{args.serve}.log", timeout_s=180)
    state = {
        "name": args.serve, "session": session, "pid": process.pid, "url": server.url,
        "config": str(args.config), "server_args": args.server_arg, "cuda_trace": cuda_trace,
        "started": datetime.now().astimezone().isoformat(timespec="seconds"),
        "started_monotonic_s": time.monotonic(), "log": str(SERVICES / f"{args.serve}.log"),
    }  # fmt: skip
    (SERVICES / f"{args.serve}.json").write_text(json.dumps(state, indent=2) + "\n")
    return state


def service_state(name: str) -> dict:
    path = SERVICES / f"{name}.json"
    if not path.exists():
        raise TraceRefused(f"no prepared service {name!r} (start it with --serve {name})")
    state = json.loads(path.read_text())
    try:
        os.kill(state["pid"], 0)
    except OSError as exc:
        raise TraceRefused(f"service {name!r} (pid {state['pid']}) is not running") from exc
    return state


def stop_service(name: str) -> None:
    state = service_state(name)
    subprocess.run(["nsys", "shutdown", f"--session={state['session']}", "--kill=sigterm"],
                   capture_output=True)  # fmt: skip
    (SERVICES / f"{name}.json").unlink()


def trace_attached(args, config, state, bundle_dir, meta, tile) -> list[dict]:
    """Capture frames from a prepared service; the service keeps running afterwards."""
    body = OpenAIChatClient().prepare(tile.png, config.model.prompt, config.model.max_tokens)
    if httpx.get(f"{state['url']}/health", timeout=5).status_code != 200:
        raise RuntimeError(f"service {state['name']} is not healthy at {state['url']}")
    asyncio.run(send_frames(state["url"], body, args.warmup, 0))
    start_tracing(args, state["session"], bundle_dir, meta)
    frames = asyncio.run(send_frames(state["url"], body, args.frames, args.period))
    meta["gpu_apps"] = gpu_apps()
    stop_tracing(state["session"], meta)
    return frames


def wait_for_file(path: Path, process: subprocess.Popen, error: Path, timeout_s: float) -> None:
    give_up_at = time.monotonic() + timeout_s
    while not path.exists():
        if error.exists():
            raise RuntimeError(f"capture worker failed:\n{error.read_text()}")
        if process.poll() is not None:
            raise RuntimeError(f"capture worker exited ({process.returncode}); see server.log")
        if time.monotonic() > give_up_at:
            raise TimeoutError(f"no {path.name} from the capture worker after {timeout_s:g} s")
        time.sleep(0.2)


def trace_worker(args, config, tenants, launch, session, bundle_dir, meta, tile) -> None:
    """Tenant 0's engine runs in process: trace a capture_worker that runs it.

    The worker writes frames.jsonl itself; returns None.
    """
    command = launch + [
        args.python, "-m", "visualizer.capture_worker", str(args.config), "--cell", args.cell,
        "--out", str(bundle_dir), "--frames", str(args.frames), "--period", str(args.period),
        "--warmup", str(args.warmup),
    ] + (["--engine", args.engine] if args.engine else []) + (
        ["--memory-history"] if args.memory_history else []
    )  # fmt: skip
    error = bundle_dir / "worker.error"
    with (bundle_dir / "server.log").open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, cwd=REPO,
            env=os.environ | tenants.tenant0_env(),
        )  # fmt: skip
        try:
            wait_for_file(bundle_dir / "worker.ready", process, error, WORKER_TIMEOUT_S)
            meta["worker"] = json.loads((bundle_dir / "worker.ready").read_text())
            start_tracing(args, session, bundle_dir, meta)
            (bundle_dir / "worker.go").write_text("")
            frames_s = args.frames * args.period + WORKER_TIMEOUT_S
            wait_for_file(bundle_dir / "worker.done", process, error, frames_s)
            stop_tracing(session, meta)
        finally:
            shutdown_session(session, process, wait_s=120)
    return None


def top_kernels(bundle_dir: Path, n: int) -> list[str]:
    """The n kernel names with the most time in the bundle (all frames, launch durations)."""
    bundle = json.loads((bundle_dir / "bundle.json").read_text())
    total: dict[str, float] = {}
    for name, dur in zip(bundle["kernels"]["name"], bundle["kernels"]["dur_us"], strict=True):
        short = bundle["names"][name]["short"]
        total[short] = total.get(short, 0.0) + dur
    return [k for k, _ in sorted(total.items(), key=lambda x: -x[1])[:n]]


def ncu_mode_args(mode: str, mps: bool) -> list[str]:
    """The mode's ncu options. Under MPS ncu supports kernel and range replay only, so "warm"
    becomes kernel replay without cache flushes: each pass then sees the L2 left by the
    previous pass and by the neighbours running at the same time."""
    args = list(NCU_MODES[mode])
    if mps and "application" in args:
        args[args.index("application")] = "kernel"
    return args


def invoking_home() -> Path:
    """The home folder of the user who ran the command: under sudo, SUDO_USER's, not /root."""
    user = os.environ.get("SUDO_USER")
    return Path(pwd.getpwnam(user).pw_dir) if user else Path.home()


PROGRAM_DIRS = (
    invoking_home() / ".cache" / "lbi-cache-history",
    invoking_home() / ".cache" / "lbi-identity",
)


def ncu_program(args: argparse.Namespace) -> Path:
    """Nsight Compute on a small program (a #19 microbenchmark), as root: application replay
    without cache flushes, so every pass reruns the deterministic program and sees the cache
    state the experiment makes; only kernels inside the NVTX ranges named by --ncu-nvtx-include.

    Runs only a program from the benchmark build folders and writes only a new folder under
    /data/projects/rohan/profiles (the capture runs as root; chown there is allowed)."""
    program = Path(args.ncu_program).resolve()
    if not any(program.is_relative_to(d.resolve()) for d in PROGRAM_DIRS if d.exists()):
        raise TraceRefused(
            f"{program}: not a benchmark build ({', '.join(map(str, PROGRAM_DIRS))})"
        )
    out = PROFILES_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-ncu-{args.name}"
    out.mkdir(parents=True)
    metrics = ["gpu__time_duration.sum", "lts__t_sector_hit_rate.pct", "lts__t_sectors.sum",
               "lts__t_sectors_lookup_miss.sum", "lts__t_sectors_lookup_hit.sum",
               "dram__bytes_read.sum", "gpc__cycles_elapsed.avg.per_second"]  # fmt: skip
    command = [str(NCU), "--target-processes", "all", "--replay-mode", "application",
               "--cache-control", "none", "--clock-control", "none", "--nvtx",
               "--nvtx-include", args.ncu_nvtx_include, "--metrics", ",".join(metrics),
               "--force-overwrite", "--export", str(out / "report"),
               str(program), *args.ncu_program_args.split()]  # fmt: skip
    env = os.environ | dict(kv.split("=", 1) for kv in args.ncu_env)
    with (out / "ncu.log").open("w") as log:
        status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    export = [str(NCU), "--import", str(out / "report.ncu-rep"), "--page", "raw", "--csv",
              "--print-nvtx-rename", "kernel"]  # fmt: skip
    raw = subprocess.run(export, capture_output=True, text=True)
    (out / "raw.csv").write_text(raw.stdout)
    meta = {"name": args.name, "program": str(program), "args": args.ncu_program_args,
            "env": args.ncu_env, "nvtx_include": args.ncu_nvtx_include, "metrics": metrics,
            "replay": "application", "cache_control": "none", "clock_control": "none",
            "exit": status, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
            "harness_commit": harness_commit(), "ncu_command": command,
            "gpu_clock_limits": gpu_clock_limits(), "device": device_snapshot()}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out


def kernel_regex(name: str) -> str:
    """ncu's --kernel-name regex for an nsys short name; nsys cuts long names with '...'."""
    if name.endswith("..."):
        return f"regex:^{re.escape(name[:-3])}"
    return f"regex:^{re.escape(name)}$"


def ncu_command(
    mode: str, kernel: str, launches: int, out: Path, mps: bool = False, skip: int = 0
) -> list[str]:
    """ncu around tenant 0's program. Under MPS ncu must be the control process with tenant 0
    as its only client (`--mps control`); each MPS client then contributes one launch, and
    ncu's counters include every client on the GPU: device-wide, not tenant 0's alone."""
    # --graph-profiling node (each kernel of a CUDA graph on its own) is ncu's default;
    # under MPS ncu refuses the option itself
    target = (
        ["--mps", "control"] if mps else ["--target-processes", "all", "--graph-profiling", "node"]
    )
    return [
        str(NCU), *target,
        "--clock-control", "none",  # do not lock the shared GPU's clock; it is recorded instead
        "--kernel-name", kernel_regex(kernel), "--launch-skip", str(skip),
        "--launch-count", str(1 if mps else launches),
        *ncu_mode_args(mode, mps), "--force-overwrite", "--export", str(out),
    ]  # fmt: skip


def mtmd_command(config, image: Path) -> list[str]:
    """One frame with llama-mtmd-cli: the same build, model, image and prompt as the server,
    then exit. Nsight Compute needs a program it can rerun (application replay)."""
    settings = config.llama_server
    return [
        str(settings.server_bin.parent / "llama-mtmd-cli"),
        "-m", str(settings.model), "--mmproj", str(settings.mmproj), "-ngl", "99",
        "-n", str(config.model.max_tokens), "--temp", "0",
        "--image", str(image), "-p", config.model.prompt,
    ]  # fmt: skip


def ncu_repeat(args: argparse.Namespace) -> Path:
    """Nsight Compute on the top kernels of a saved bundle, as a separate repeat (own run ID).

    Sets up the cell's tenancy (MPS partition, neighbours idle or busy), then for each kernel
    name runs one llama-mtmd-cli frame of tenant 0 under ncu. Writes
    BUNDLE/ncu/<repeat>/<kernel>.{ncu-rep,raw.csv,log} and repeat.json. ncu numbers come
    from this run, never from the bundle's own launches: the viewer labels them so.
    """
    config = config_module.load(args.config)
    cell = config.cell(args.cell)
    bundle_dir = args.ncu_into
    repeat = f"{datetime.now():%Y%m%d-%H%M%S}-{args.name}-{args.ncu_mode}"
    out_dir = bundle_dir / "ncu" / repeat
    out_dir.mkdir(parents=True)
    if args.ncu_plan:
        # exact launches from visualizer/scripts/ncu_plan.py: one launch of each kernel group
        planned = json.loads(args.ncu_plan.read_text())["groups"]
        targets = [
            (g["group"], g["kernel"], g["skip"], 1) for g in planned if g.get("skip") is not None
        ]
    else:
        names = args.ncu_kernel or top_kernels(bundle_dir, args.ncu_top)
        targets = [(name, name, 0, args.ncu_launches) for name in names]
    kernels = [t[0] for t in targets]
    tiles, _ = load_tiles(config.tiles)
    tile = next((t for t in tiles if t.tile_id == args.ncu_tile), tiles[0])
    image = out_dir / "tile.png"  # the same bytes the server would get
    image.write_bytes(tile.png)
    preflight = check_gpu_load(
        config.harness.gpu_load_limit_pct, config.harness.preflight_window_s, False
    )
    loads = preflight.loads()
    meta = {
        "repeat": repeat, "bundle": bundle_dir.name, "mode": args.ncu_mode,
        "ncu_args": NCU_MODES[args.ncu_mode], "clock_control": "none",
        "launches_per_kernel": args.ncu_launches, "kernels": kernels,
        "plan": str(args.ncu_plan) if args.ncu_plan else None,
        "targets": [{"group": g, "kernel": n, "launch_skip": k, "launch_count": c}
                    for g, n, k, c in targets],
        "cell": cell.id, "sharing": cell.sharing, "tenants": cell.tenants, "load": cell.load,
        "tile": tile.tile_id, "program": "llama-mtmd-cli (one frame, then exit)",
        "notes": args.notes, "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "harness_commit": harness_commit(),
        "ncu_version": subprocess.run([str(NCU), "--version"], capture_output=True,
                                      text=True).stdout.strip().splitlines()[-1],
        "preflight": {"peak_pct": max(loads) if loads else None, "verdict": preflight.verdict},
        "gpu_clock_limits_before": gpu_clock_limits(),
        "device": device_snapshot(),
        "results": {},
    }  # fmt: skip
    mps = cell.sharing.startswith("mps")
    meta["ncu_args"] = ncu_mode_args(args.ncu_mode, mps)
    meta["counter_scope"] = (
        "device-wide: under MPS ncu counts every client on the GPU, tenant 0 and neighbours"
        if mps
        else "tenant 0's kernel (time-sliced GPU: no other context runs inside its launch)"
    )
    with Tenants(config, cell, out_dir) as tenants:
        meta["tenancy"] = tenants.describe()
        env = os.environ | tenants.tenant0_env()
        for kernel, name, skip, launches in targets:
            stem = out_dir / "".join(c if c.isalnum() or c == "_" else "_" for c in kernel)
            command = ncu_command(args.ncu_mode, name, launches, stem, mps, skip)
            command += mtmd_command(config, image)
            started = time.monotonic()
            with stem.with_suffix(".log").open("w") as log:
                status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env=env).returncode  # fmt: skip
            report = stem.with_suffix(".ncu-rep")
            if report.exists():
                raw = subprocess.run([str(NCU), "--import", str(report), "--page", "raw", "--csv"],
                                     capture_output=True, text=True).stdout  # fmt: skip
                stem.with_suffix(".raw.csv").write_text(raw)
            meta["results"][kernel] = {
                "exit": status, "seconds": round(time.monotonic() - started, 1),
                "report": report.name if report.exists() else None,
            }  # fmt: skip
            print(f"{kernel}: exit {status}, {meta['results'][kernel]['seconds']} s", flush=True)
    meta["gpu_clock_limits_after"] = gpu_clock_limits()
    (out_dir / "repeat.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


def capture(args: argparse.Namespace) -> Path:
    config = config_module.load(args.config)
    cell = (
        config.cell(args.cell)
        if args.cell
        else CellConfig(id=args.name, cadence_s=args.period, frames=args.frames)
    )
    # Before anything starts: a trace that cannot record this cell is a usage error.
    trace, cuda_trace = cuda_trace_args(cell.sharing, args.cuda_trace)
    selection = select(config, args.engine)
    if selection.engine == "dummy":
        raise TraceRefused("the dummy engine runs nothing on the GPU; there is nothing to trace")
    in_process = selection.engine not in SERVER_ENGINES
    if in_process and not args.cell:
        raise TraceRefused(f"engine {selection.engine!r} runs the policy a cell names: give --cell")
    preflight = check_gpu_load(
        config.harness.gpu_load_limit_pct, config.harness.preflight_window_s, False
    )
    loads = preflight.loads()
    if preflight.verdict != PASS:
        peak = f"peak {max(loads):g}%" if loads else "no readable sample"
        message = (
            f"GPU {'busy' if preflight.verdict == BUSY else preflight.verdict}: {peak} over "
            f"{config.harness.preflight_window_s:g} s, limit "
            f"{config.harness.gpu_load_limit_pct:g}%."
        )
        if not args.allow_busy_gpu:
            raise GpuBusy(message + " Nothing was started.")
        print(f"{message} Capturing anyway (--allow-busy-gpu): not valid for timing.")
    nsys_environment()
    bundle_dir = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-{args.name}"
    bundle_dir.mkdir(parents=True)
    session = f"lbi-{bundle_dir.name}"
    tiles, tile_source = load_tiles(config.tiles) if config.stack == "A" else ([None], None)

    meta = {
        "name": args.name,
        "notes": args.notes,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "harness_commit": harness_commit(),
        "config": str(args.config),
        "cell": cell.id if args.cell else None,
        "tenants": cell.tenants,
        "load": cell.load,
        "sharing": cell.sharing,
        "server_args": args.server_arg,
        "frames": args.frames,
        "warmup_frames": args.warmup,
        "period_s": args.period,
        "tile": tiles[0].tile_id if tiles[0] else None,
        "tiles": tile_source,
        "stack": config.stack,
        "serving": selection.describe(),
        "measured_tenant": (
            "visualizer.capture_worker (engine in process) under nsys"
            if in_process
            else "host server process under nsys"
        ),
        "nsys_version": nsys("--version").strip(),
        "gpu_metrics": args.gpu_metrics,
        "soc_metrics": args.soc_metrics,
        "cuda_memory_usage": args.cuda_memory_usage,
        "memory_history": args.memory_history,
        "os_scheduler": args.os_scheduler,
        "device_samples_requested": args.device_samples,
        "soc_settle_s": args.soc_settle if args.soc_metrics else None,
        "deadline_s": args.deadline,
        "deadline_origin": "request send" if args.deadline else None,
        "preflight": {
            "limit_pct": config.harness.gpu_load_limit_pct,
            "window_s": config.harness.preflight_window_s,
            "peak_pct": max(loads) if loads else None,
            "samples": len(loads),
            "verdict": preflight.verdict,
        },
        # --allow-busy-gpu on a busy GPU: the capture checks that things run, its times
        # and DRAM numbers are not measurements. The bundle repeats this as a warning.
        "valid_for_timing": preflight.verdict == PASS,
        "device": device_snapshot(),
    }

    if args.attach:  # a prepared service (--serve): no tenancy set up here, nothing stopped
        state = service_state(args.attach)
        meta |= {"attached_to": state, "cuda_trace": state["cuda_trace"],
                 "measured_tenant": "prepared service under nsys (--attach)",
                 "tenancy": {"note": "attached to a prepared service; no neighbours"}}  # fmt: skip
        frames = trace_attached(args, config, state, bundle_dir, meta, tiles[0])
    else:
        with Tenants(config, cell, bundle_dir) as tenants:
            meta["tenancy"] = tenants.describe()
            meta["cuda_trace"] = cuda_trace
            launch = ["nsys", "launch", f"--session-new={session}", *trace, *run_as_args()]
            if args.cuda_memory_usage:  # CUDA allocations and frees over time (#19 Tier 1)
                launch.insert(3, "--cuda-memory-usage=true")
            traced = trace_worker if in_process else trace_server
            frames = traced(args, config, tenants, launch, session, bundle_dir, meta, tiles[0])
    if frames is not None:
        (bundle_dir / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    (bundle_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    nsys(
        "export", "--type=sqlite", "--force-overwrite=true",
        f"--output={bundle_dir / 'profile.sqlite'}", str(bundle_dir / "profile.nsys-rep"),
    )  # fmt: skip
    if (bundle_dir / "memory_snapshot.pickle").exists():
        from visualizer import torch_memory

        torch_memory.write(bundle_dir)  # memory_events.csv, memory_plan.json (before the bundle)
    bundle_module.build(bundle_dir)
    return bundle_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # optional only for --stop, which needs nothing but the service name (2026-12-19: a required
    # config made `--stop NAME` fail and left a prepared service holding the GPU for 2 hours)
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--name", help="short label, e.g. alone or fa-off (needed to capture)")
    parser.add_argument("--cell", help="take neighbours and sharing from this cell of CONFIG")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--period", type=float, default=3.0, help="seconds between frames")
    parser.add_argument("--server-arg", action="append", default=[], help="extra llama-server arg")
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--deadline", type=float, help="deadline D in seconds from request send (for the viewer)"
    )
    parser.add_argument("--gpu-metrics", action="store_true", help="needs root; no DRAM on Thor")
    parser.add_argument(
        "--soc-metrics", action="store_true", help="DRAM throughput by source (t264); needs root"
    )
    parser.add_argument(
        "--soc-settle", type=float, default=30.0,
        help="with --soc-metrics, seconds to wait after nsys start before the first frame",
    )  # fmt: skip
    parser.add_argument(
        "--cuda-trace",
        choices=["auto", "hardware", "software"],
        default="auto",
        help="nsys CUDA trace; auto = software under MPS, hardware otherwise",
    )
    parser.add_argument(
        "--cuda-memory-usage", action="store_true",
        help="nsys records CUDA allocations and frees over time (#19 Tier 1)",
    )  # fmt: skip
    parser.add_argument(
        "--memory-history", action="store_true",
        help="in-process (PyTorch) engines: record the caching allocator's history (#19 Step 4)",
    )  # fmt: skip
    parser.add_argument(
        "--device-samples", action="store_true",
        help="run the harness device samplers (power, clocks, GPU load) while tracing",
    )  # fmt: skip
    parser.add_argument(
        "--os-scheduler", action="store_true",
        help="record OS thread scheduling of the traced process (nsys --cpuctxsw)",
    )  # fmt: skip
    parser.add_argument("--engine", help="replace the config's [serving] engine")
    parser.add_argument(
        "--allow-busy-gpu", action="store_true",
        help="capture on a busy GPU to check that it works; marked not valid for timing",
    )  # fmt: skip
    parser.add_argument(
        "--python", default=sys.executable,
        help="interpreter for an in-process engine's worker (the stack's environment)",
    )  # fmt: skip
    parser.add_argument("--out", type=Path, default=PROFILES_DIR)
    svc = parser.add_argument_group("prepared service (#43 step 5: attach)")
    svc.add_argument("--serve", metavar="NAME", help="start tenant 0's server under nsys; keep it")
    svc.add_argument("--attach", metavar="NAME", help="capture frames from a prepared service")
    svc.add_argument("--stop", metavar="NAME", help="end a prepared service")
    ncu = parser.add_argument_group("Nsight Compute repeat (#19 Step 3; root, needs --cell)")
    ncu.add_argument("--ncu-into", type=Path, help="saved bundle: run ncu on its top kernels")
    ncu.add_argument("--ncu-mode", choices=sorted(NCU_MODES), default="cold")
    ncu.add_argument("--ncu-top", type=int, default=6, help="how many top kernel names")
    ncu.add_argument("--ncu-kernel", action="append", help="kernel name (repeatable)")
    ncu.add_argument("--ncu-launches", type=int, default=2, help="launches per kernel name")
    ncu.add_argument("--ncu-tile", default="00000")
    ncu.add_argument("--ncu-plan", type=Path, help="plan.json from scripts/ncu_plan.py")
    ncu.add_argument("--ncu-program", help="Nsight Compute on this benchmark build (root)")
    ncu.add_argument("--ncu-program-args", default="", help="its arguments, space-separated")
    ncu.add_argument("--ncu-env", action="append", default=[], help="KEY=VALUE for the program")
    ncu.add_argument("--ncu-nvtx-include", default="timed/", help="NVTX ranges to profile")
    args = parser.parse_args()
    if args.stop:
        stop_service(args.stop)
        print(f"service {args.stop} stopped")
        return
    if args.engine != "dummy":
        gpuq.require_access()  # another job holds the GPU, or is waiting for it: do not start
    if args.ncu_program:
        if not args.name:
            parser.error("--ncu-program needs --name")
        print(f"ncu program run: {ncu_program(args)}")
        return
    if args.config is None:
        parser.error("CONFIG is needed (only --stop and --ncu-program work without it)")
    if args.serve:
        state = serve(args)
        where = f"pid {state['pid']}, {state['url']}, session {state['session']}"
        print(f"service {state['name']}: {where}")
        return
    if not args.name:
        parser.error("--name is needed to capture")
    if args.ncu_into:
        if not args.cell:
            parser.error("--ncu-into needs --cell (the tenancy to set up)")
        if not (args.ncu_into / "bundle.json").exists():
            # runs as root: never create folders at a path that is not a saved bundle
            parser.error(f"--ncu-into {args.ncu_into}: no bundle.json there")
        print(f"ncu repeat: {ncu_repeat(args)}")
        return
    try:
        bundle_dir = capture(args)
    except TraceRefused as exc:
        parser.error(str(exc))
    except GpuBusy as exc:
        print(f"capture stopped: {exc}")
        raise SystemExit(3) from exc
    print(f"bundle: {bundle_dir}")


if __name__ == "__main__":
    main()
