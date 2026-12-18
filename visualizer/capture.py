"""Profile a few served frames with nsys and save them as a bundle.

    uv run python -m visualizer.capture CONFIG --name alone [--frames 5] [--period 3]
        [--cell CELL_ID]             neighbours and GPU sharing from that cell of CONFIG
        [--server-arg=--flash-attn=off ...]
        [--notes "why this capture"]
        [--cuda-trace auto|hardware|software]
        [--deadline SECONDS]         D for this capture, from request send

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
import subprocess
import time
from datetime import datetime
from pathlib import Path

import httpx

from harness import config as config_module
from harness.config import CellConfig
from harness.device import device_snapshot
from harness.engines.llama_server import server_command
from harness.engines.openai_chat import OpenAIChatClient
from harness.preflight import BUSY, PASS, check_gpu_load
from harness.runner import harness_commit
from harness.tenancy import Tenants, server_config
from harness.tiles import load_tiles
from visualizer import bundle as bundle_module

PROFILES_DIR = Path("/data/projects/rohan/profiles")
GPU_CLOCK = Path("/sys/class/devfreq/gpu-gpc-0/cur_freq")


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


def collection_args(gpu_metrics: bool, soc_metrics: bool = False) -> list[str]:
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


def wait_until_healthy(url: str, process: subprocess.Popen, timeout_s: float = 180) -> None:
    give_up_at = time.monotonic() + timeout_s
    while time.monotonic() < give_up_at:
        if process.poll() is not None:
            raise RuntimeError("llama-server exited early; see server.log")
        try:
            if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"llama-server not healthy after {timeout_s} s")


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
                    "latency_ms": (reply.t_last_token - t_send) * 1e3,
                    "prompt_ms": reply.engine_prompt_ms,
                    "n_prompt_tokens": reply.n_prompt_tokens,
                    "text": reply.text,
                }
            )
    return rows


def gpu_clock_mhz() -> float | None:
    try:
        return int(GPU_CLOCK.read_text()) / 1e6
    except (OSError, ValueError):
        return None


def capture(args: argparse.Namespace) -> Path:
    config = config_module.load(args.config)
    cell = (
        config.cell(args.cell)
        if args.cell
        else CellConfig(id=args.name, cadence_s=args.period, frames=args.frames)
    )
    # Before anything starts: a trace that cannot record this cell is a usage error.
    trace, cuda_trace = cuda_trace_args(cell.sharing, args.cuda_trace)
    preflight = check_gpu_load(
        config.harness.gpu_load_limit_pct, config.harness.preflight_window_s, False
    )
    loads = preflight.loads()
    if preflight.verdict != PASS:
        peak = f"peak {max(loads):g}%" if loads else "no readable sample"
        raise GpuBusy(
            f"GPU {'busy' if preflight.verdict == BUSY else preflight.verdict}: {peak} over "
            f"{config.harness.preflight_window_s:g} s, limit "
            f"{config.harness.gpu_load_limit_pct:g}%. Nothing was started."
        )
    nsys_environment()
    bundle_dir = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-{args.name}"
    bundle_dir.mkdir(parents=True)
    tiles, tile_source = load_tiles(config.tiles)
    body = OpenAIChatClient().prepare(tiles[0].png, config.model.prompt, config.model.max_tokens)
    session = f"lbi-{bundle_dir.name}"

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
        "tile": tiles[0].tile_id,
        "tiles": tile_source,
        "measured_tenant": "host process under nsys",
        "nsys_version": nsys("--version").strip(),
        "gpu_metrics": args.gpu_metrics,
        "soc_metrics": args.soc_metrics,
        "soc_settle_s": args.soc_settle if args.soc_metrics else None,
        "deadline_s": args.deadline,
        "deadline_origin": "request send" if args.deadline else None,
        "preflight": {
            "limit_pct": config.harness.gpu_load_limit_pct,
            "window_s": config.harness.preflight_window_s,
            "peak_pct": max(loads) if loads else None,
            "samples": len(loads),
        },
        "device": device_snapshot(),
    }

    with Tenants(config, cell, bundle_dir) as tenants:
        meta["tenancy"] = tenants.describe()
        server = server_config(config, config.llama_server.port, None, tenants.tenant0_env())
        meta["cuda_trace"] = cuda_trace
        command = ["nsys", "launch", f"--session-new={session}", *trace, *run_as_args()]
        command += server_command(server) + args.server_arg
        with (bundle_dir / "server.log").open("w") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, env=os.environ | server.env
            )
            try:
                wait_until_healthy(server.url, process)
                asyncio.run(send_frames(server.url, body, args.warmup, 0))
                meta["gpu_clock_mhz_before"] = gpu_clock_mhz()
                collect = collection_args(args.gpu_metrics, args.soc_metrics)
                output = f"--output={bundle_dir / 'profile'}"
                nsys("start", f"--session={session}", *collect, output)
                if args.soc_metrics:
                    # nsys starts SoC sampling seconds after the trace (19 s on 2026-12-17):
                    # wait, so every traced frame has DRAM samples. The bundle checks coverage.
                    time.sleep(args.soc_settle)
                frames = asyncio.run(send_frames(server.url, body, args.frames, args.period))
                nsys("stop", f"--session={session}")
                meta["gpu_clock_mhz_after"] = gpu_clock_mhz()
            finally:
                subprocess.run(
                    ["nsys", "shutdown", f"--session={session}", "--kill=sigterm"],
                    capture_output=True,
                )
                process.wait(timeout=60)

    (bundle_dir / "frames.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames))
    (bundle_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    nsys(
        "export", "--type=sqlite", "--force-overwrite=true",
        f"--output={bundle_dir / 'profile.sqlite'}", str(bundle_dir / "profile.nsys-rep"),
    )  # fmt: skip
    bundle_module.build(bundle_dir)
    return bundle_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--name", required=True, help="short label, e.g. alone or fa-off")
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
    parser.add_argument("--out", type=Path, default=PROFILES_DIR)
    args = parser.parse_args()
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
