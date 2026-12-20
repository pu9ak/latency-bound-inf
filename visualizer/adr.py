"""ADR: address-trace (or warp-time) replay of one frame of tenant 0 (#17 "ADR", #43 step 9).

    uv run python -m visualizer.adr CONFIG --into BUNDLE --cell CELL --frame K \\
        [--kernel-regex RE] [--mode addresses|warp-time] [--engine NAME] [--python PY]
    uv run python -m visualizer.adr --summary BUNDLE/adr/<run>

A replay, run only when a question needs addresses (normal captures never load NVBit). It
replays the saved capture's input with any engine the harness serves: visualizer.capture_worker
starts the engine through harness.serving (llama-server, an in-process LeRobot policy, ...) and
sends the bundle's warm-up frames, then frames 0..K+1, back to back. The NVBit tool
(visualizer/adr/, built into ~/.cache/lbi-adr/) is loaded into every CUDA process the worker
starts (CUDA_INJECTION64_PATH is inherited); it traces only launches made while the arm file
exists, and the worker keeps that file only while frame K is in flight. Frame K+1 closes the
window. --kernel-regex limits tracing to the kernels a question names: whole frames of a large
model take tens of minutes (about 0.5 M warp records per second).

Output, in BUNDLE/adr/<run>/: repeat.json, frames.jsonl, the engine's log, and one folder per
CUDA process, pid-<pid>/: allocations.csv (that process's whole lifetime) and window-0/
(launches.csv, footprint.csv, instructions.csv, meta.json). Instrumentation slows every traced
kernel, so the replay's times are not measurements; its footprints are.

--mode warp-time records, instead of addresses, each traced warp's start and end (%globaltimer
and clock64), its SM and hardware warp slot, and how many EXITs its lanes took, in
pid-<pid>/window-0/warps.csv. Nothing crosses to the host while a kernel runs, but each warp
still runs two short hooks: on a toy kernel they add a constant of about 5 us per warp (spread
within 0.4 us), so spreads between warps are readable, absolute warp times are not.

CUDA graphs are switched off in the replay (GRAPHS_OFF, per engine): the tool switches tracing
per launch, which kernels inside a graph do not allow. The kernels and their inputs are the
same; the launch path differs. The tool counts graph launches made while armed.
"""

import argparse
import bisect
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from harness import config as config_module
from harness.device import device_snapshot
from harness.preflight import check_gpu_load
from harness.runner import harness_commit
from harness.tenancy import Tenants
from visualizer.capture import REPO, WORKER_TIMEOUT_S, gpu_clock_limits, wait_for_file

SOURCE_DIR = Path(__file__).resolve().parent / "adr"
TOOL_DIR = Path.home() / ".cache" / "lbi-adr"
CUDA_BIN = Path("/usr/local/cuda/bin")  # NVBit runs cuobjdump from PATH

# How each engine runs without CUDA graphs. An engine not listed here is refused, so a new
# engine (harness.serving.ENGINES) states this before its first replay. For server engines
# that take a flag rather than a variable (vLLM: --enforce-eager, SGLang:
# --disable-cuda-graph), the engine's harness config carries the flag.
GRAPHS_OFF = {
    "llama": {"GGML_CUDA_DISABLE_GRAPHS": "1"},
    "lerobot": {},  # PyTorch eager: the policies use no CUDA graphs
}


def source_hash() -> str:
    """The tool build's name: SHA-256 of its sources, as the build step names it."""
    parts = ["adr.cu", "inject_funcs.cu", "common.h", "CMakeLists.txt"]
    return hashlib.sha256(b"".join((SOURCE_DIR / p).read_bytes() for p in parts)).hexdigest()[:12]


def tool_path() -> Path:
    path = TOOL_DIR / f"adr-{source_hash()}.so"
    if not path.exists():
        raise FileNotFoundError(
            f"{path}: build the tool for these sources first (see visualizer/adr/CMakeLists.txt)"
        )
    return path


def adr_repeat(args: argparse.Namespace) -> Path:
    config = config_module.load(args.config)
    cell = config.cell(args.cell)
    bundle_meta = json.loads((args.into / "meta.json").read_text())
    engine = args.engine or (bundle_meta.get("serving") or {}).get("engine")
    if engine not in GRAPHS_OFF:
        raise SystemExit(
            f"engine {engine!r}: no entry in visualizer.adr.GRAPHS_OFF (how to run it "
            "without CUDA graphs); add one before replaying"
        )
    tool = tool_path()
    run = f"{datetime.now():%Y%m%d-%H%M%S}-{args.name}-frame{args.frame}"
    out_dir = args.into / "adr" / run
    out_dir.mkdir(parents=True)
    warmup = bundle_meta.get("warmup_frames", 3)
    preflight = check_gpu_load(
        config.harness.gpu_load_limit_pct, config.harness.preflight_window_s, False
    )
    loads = preflight.loads()
    meta = {
        "run": run, "bundle": args.into.name, "frame": args.frame, "cell": cell.id,
        "sharing": cell.sharing, "tenants": cell.tenants, "load": cell.load, "engine": engine,
        "warmup_frames": warmup,
        "replay": f"capture_worker: {warmup} warm-up frames, frames 0..{args.frame + 1} back to "
                  f"back; frame {args.frame} traced",
        "tool": str(tool), "tool_sha256": hashlib.sha256(tool.read_bytes()).hexdigest(),
        "tool_source_hash": source_hash(), "graphs_off_env": GRAPHS_OFF[engine],
        "mode": args.mode,
        "kernel_regex": args.kernel_regex, "notes": args.notes,
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "harness_commit": harness_commit(),
        "preflight": {"peak_pct": max(loads) if loads else None, "verdict": preflight.verdict},
        "valid_for_timing": False,
        "gpu_clock_limits_before": gpu_clock_limits(), "device": device_snapshot(),
    }  # fmt: skip
    command = [
        args.python, "-m", "visualizer.capture_worker", str(args.config), "--cell", cell.id,
        "--out", str(out_dir), "--frames", str(args.frame + 2), "--period", "0",
        "--warmup", str(warmup), "--arm-file", str(out_dir / "armed"),
        "--arm-frame", str(args.frame), "--engine", engine,
    ]  # fmt: skip
    with Tenants(config, cell, out_dir) as tenants:
        meta["tenancy"] = tenants.describe()
        env = os.environ | tenants.tenant0_env() | GRAPHS_OFF[engine] | {
            "CUDA_INJECTION64_PATH": str(tool), "ADR_OUT": str(out_dir),
            "ADR_ARM_FILE": str(out_dir / "armed"), "ADR_MODE": args.mode,
            "PATH": f"{CUDA_BIN}:{os.environ.get('PATH', '')}",
        }  # fmt: skip
        if args.kernel_regex:
            env["ADR_KERNEL_REGEX"] = args.kernel_regex
        error = out_dir / "worker.error"
        with (out_dir / "worker.log").open("w") as log:
            process = subprocess.Popen(
                command, stdout=log, stderr=subprocess.STDOUT, cwd=REPO, env=env
            )
            try:
                wait_for_file(out_dir / "worker.ready", process, error, WORKER_TIMEOUT_S)
                meta["worker"] = json.loads((out_dir / "worker.ready").read_text())
                (out_dir / "worker.go").write_text("")
                wait_for_file(out_dir / "worker.done", process, error, args.timeout)
                process.wait(timeout=600)  # the engine stops; the tool writes on context end
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=120)
                (out_dir / "armed").unlink(missing_ok=True)
    meta["processes"] = sorted(p.name for p in out_dir.glob("pid-*"))
    meta["gpu_clock_limits_after"] = gpu_clock_limits()
    (out_dir / "repeat.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out_dir


# ---- reading a replay ----------------------------------------------------------------------


def traced_processes(run_dir: Path) -> list[Path]:
    """The pid-<pid> folders with a closed window (processes that ran traced launches)."""
    return sorted(p for p in run_dir.glob("pid-*") if (p / "window-0" / "meta.json").exists())


def allocations(proc_dir: Path) -> list[dict]:
    """Live device ranges of one process at its window: plain allocations and VMM maps.

    Each range: start, end, kind (alloc or map), the API, and the time it appeared. A range
    freed or unmapped before the window closed is dropped."""
    window = json.loads((proc_dir / "window-0" / "meta.json").read_text())
    live: dict[int, dict] = {}
    with (proc_dir / "allocations.csv").open() as f:
        for row in csv.DictReader(f):
            t, ptr, size = int(row["t_ns"]), int(row["ptr"]), int(row["size"])
            if t > window["t_close_ns"]:
                break
            if row["event"] in ("alloc", "map"):
                live[ptr] = {"start": ptr, "end": ptr + size, "kind": row["event"],
                             "api": row["api"], "t_ns": t}  # fmt: skip
            elif row["event"] in ("free", "unmap"):
                live.pop(ptr, None)
    return sorted(live.values(), key=lambda r: r["start"])


def summary(proc_dir: Path) -> dict:
    """One process: per kernel name, traced launches and bytes read and written; the share of
    traced bytes inside a known allocation (the rest is unattributed, e.g. a global variable or
    memory the tool does not see allocated)."""
    window = proc_dir / "window-0"
    meta = json.loads((window / "meta.json").read_text())
    ranges = allocations(proc_dir)
    starts = [r["start"] for r in ranges]

    def inside(start: int, end: int) -> int:
        i = max(0, bisect.bisect_right(starts, start) - 1)
        n = 0
        while i < len(ranges) and ranges[i]["start"] < end:
            n += max(0, min(end, ranges[i]["end"]) - max(start, ranges[i]["start"]))
            i += 1
        return n

    per_kernel: dict[str, dict] = defaultdict(lambda: {"launches": 0, "read": 0, "write": 0})
    with (window / "launches.csv").open() as f:
        for r in csv.DictReader(f):
            if r["traced"] == "1":
                k = per_kernel[r["kernel"].split("(")[0]]
                k["launches"] += 1
                k["read"] += int(r["read_bytes"])
                k["write"] += int(r["write_bytes"])
    total = attributed = 0
    with (window / "footprint.csv").open() as f:
        for row in csv.DictReader(f):
            s, e = int(row["start"]), int(row["end"])
            total += e - s
            attributed += inside(s, e)
    return {
        "window": meta, "live_ranges": len(ranges),
        "bytes_in_known_allocations_pct": 100 * attributed / total if total else None,
        "kernels": dict(sorted(per_kernel.items(), key=lambda kv: -kv[1]["read"])),
    }  # fmt: skip


def warp_summary(proc_dir: Path) -> list[dict]:
    """Warp-time mode: per traced launch, warps, SMs, and the spread of warp starts, ends and
    durations (ns, from warps.csv)."""
    rows = list(csv.DictReader((proc_dir / "window-0" / "warps.csv").open()))
    by_launch: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_launch[r["launch_id"]].append(r)
    out = []
    for lid, ws in by_launch.items():
        start = [int(r["t_start_ns"]) for r in ws]
        end = [int(r["t_end_ns"]) for r in ws]
        dur = sorted(e - s for s, e in zip(start, end, strict=True))
        out.append({
            "launch_id": int(lid), "warps": len(ws), "sms": len({r["smid"] for r in ws}),
            "span_us": (max(end) - min(start)) / 1e3,
            "start_spread_us": (max(start) - min(start)) / 1e3,
            "duration_us_median": dur[len(dur) // 2] / 1e3,
            "duration_us_p95": dur[int(0.95 * (len(dur) - 1))] / 1e3,
            "duration_us_max": dur[-1] / 1e3,
        })  # fmt: skip
    return sorted(out, key=lambda r: r["launch_id"])


def print_summary(run_dir: Path) -> None:
    for proc in traced_processes(run_dir):
        if (proc / "window-0" / "warps.csv").exists():
            w = json.loads((proc / "window-0" / "meta.json").read_text())
            print(f"{run_dir.name}/{proc.name}: warp-time, {w['launches_traced']} traced launches")
            print(f"  {'launch':>7} {'warps':>6} {'SMs':>4} {'span us':>9} {'start spread':>12} "
                  f"{'dur med':>8} {'p95':>8} {'max':>8}")  # fmt: skip
            for r in warp_summary(proc)[:40]:
                print(f"  {r['launch_id']:7d} {r['warps']:6d} {r['sms']:4d} {r['span_us']:9.1f} "
                      f"{r['start_spread_us']:12.1f} {r['duration_us_median']:8.1f} "
                      f"{r['duration_us_p95']:8.1f} {r['duration_us_max']:8.1f}")  # fmt: skip
            continue
        s = summary(proc)
        w = s["window"]
        print(f"{run_dir.name}/{proc.name}: {w['launches']} launches, {w['launches_traced']} "
              f"traced, {w['records_received']} records, lost {w['records_lost']}, drained "
              f"{w['drained']}, graph launches not traced "
              f"{w['graph_node_launches_while_armed_not_traced']}")  # fmt: skip
        pct = s["bytes_in_known_allocations_pct"]
        where = f"{pct:.1f}%" if pct is not None else "-"
        print(f"  traced bytes inside known allocations: {where} ({s['live_ranges']} ranges)")
        print(f"  {'kernel':48} {'launches':>8} {'read MB':>10} {'write MB':>10}")
        for name, k in list(s["kernels"].items())[:25]:
            print(f"  {name[:48]:48} {k['launches']:8d} {k['read'] / 1e6:10.2f} "
                  f"{k['write'] / 1e6:10.2f}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path, nargs="?")
    parser.add_argument("--into", type=Path, help="saved bundle to add the replay to")
    parser.add_argument("--cell", help="cell of CONFIG: neighbours and sharing to set up")
    parser.add_argument("--frame", type=int, default=2, help="frame index to trace")
    parser.add_argument("--engine", help="replace the bundle's engine")
    parser.add_argument("--python", default=sys.executable, help="the engine stack's python")
    parser.add_argument("--kernel-regex", help="trace only kernels whose name matches")
    parser.add_argument("--mode", choices=["addresses", "warp-time"], default="addresses")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds for the frames")
    parser.add_argument("--name", default="adr")
    parser.add_argument("--notes", default="")
    parser.add_argument("--summary", type=Path, help="print a replay's summary; run nothing")
    args = parser.parse_args()
    if args.summary:
        print_summary(args.summary)
        return
    if not (args.config and args.into and args.cell):
        parser.error("CONFIG, --into and --cell are needed to replay")
    if not (args.into / "bundle.json").exists():
        parser.error(f"--into {args.into}: no bundle.json there")
    print(f"adr replay: {adr_repeat(args)}")


if __name__ == "__main__":
    main()
