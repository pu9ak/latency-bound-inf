"""Measure the Thor's memory speeds (#19 Step 1) and save the raw repeats.

    uv run python visualizer/scripts/thor_memory_speeds.py --out DIR [--reps 5] [--allow-busy-gpu]
    uv run python visualizer/scripts/thor_memory_speeds.py --summary DIR/thor_memory_speeds.csv

Compiles thor_memory_speeds.cu (nvcc, sm_110) and runs:
- chase: one thread follows a random cycle of 128-byte lines, 4 KiB to 512 MiB, through
  L1 and L2 (ca) and through L2 only (cg). Latency = cycles (or ns) per load. Sizes that
  fit in L1 give L1 latency, sizes inside the 32 MiB L2 give L2 latency, the rest DRAM.
- stream: all SMs read, then copy, a buffer of 1 MiB to 1 GiB. Bandwidth = bytes / time.

Writes DIR/thor_memory_speeds.csv (one row per repeat, raw: cycles, ns, bytes, the GPU clock
before and after) and DIR/meta.json (device, GPU load preflight, clock, commit). Statistics
come from --summary, offline. Like visualizer.capture, it refuses a busy GPU unless
--allow-busy-gpu, which marks the run not valid for timing.

The GPU clock is not pinned unless `sudo jetson_clocks` ran first; each row records the
clock, so a row whose clock moved can be left out.
"""

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
from collections import defaultdict
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from harness.device import device_snapshot
from harness.mps import Mps
from harness.preflight import PASS, check_gpu_load
from harness.runner import harness_commit
from visualizer.capture import gpu_clock_limits

SOURCE = Path(__file__).with_suffix(".cu")
BUILD = Path.home() / ".cache" / "lbi-thor-memory-speeds"
NVCC = "/usr/local/cuda/bin/nvcc"
KIB, MIB = 1 << 10, 1 << 20
CHASE_SIZES = [4 * KIB << i for i in range(18)]  # 4 KiB .. 512 MiB
STREAM_SIZES = [MIB << i for i in range(11)]  # 1 MiB .. 1 GiB


def build() -> Path:
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    binary = BUILD / f"thor_memory_speeds-{digest}"
    if not binary.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        subprocess.run([NVCC, "-O3", "-arch=sm_110", "-o", str(binary), str(SOURCE)], check=True)
    return binary


def run(
    binary: Path, test: str, reps: int, sizes: list[int], env: dict | None = None
) -> list[dict]:
    result = subprocess.run(
        [str(binary), test, str(reps), *map(str, sizes)], capture_output=True, text=True,
        env=None if env is None else os.environ | env,
    )  # fmt: skip
    if result.returncode != 0:
        raise RuntimeError(f"{binary.name} {test} failed:\n{result.stderr}")
    return list(csv.DictReader(result.stdout.splitlines()))


def measure(args) -> Path:
    preflight = check_gpu_load(10.0, 20.0, False)
    loads = preflight.loads()
    if preflight.verdict != PASS and not args.allow_busy_gpu:
        raise SystemExit(f"GPU {preflight.verdict} (peak {max(loads, default=0):g}%); not run")
    suffix = f"-mps{args.mps_sms}sm" if args.mps_sms else ""
    out = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-thor-memory-speeds{suffix}"
    out.mkdir(parents=True)
    binary = build()
    limits_before = gpu_clock_limits()
    # --mps-sms N: run inside an N-SM MPS partition (checks how L2 bandwidth scales with SMs)
    mps = (
        Mps("mps-partitioned", 1, Path.home() / ".lbi-mps", (args.mps_sms,))
        if args.mps_sms else nullcontext(None)
    )  # fmt: skip
    with mps as daemon:
        env = daemon.env(0) if daemon else None
        rows = run(binary, "chase", args.reps, CHASE_SIZES, env) + run(
            binary, "stream", args.reps, STREAM_SIZES, env
        )
        partition = daemon.describe() if daemon else None
    with (out / "thor_memory_speeds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "harness_commit": harness_commit(),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "binary": binary.name,
        "reps": args.reps,
        "line_bytes": 128,
        "preflight": {"verdict": preflight.verdict, "peak_pct": max(loads, default=None)},
        "gpu_clock_limits_before": limits_before,
        "gpu_clock_limits_after": gpu_clock_limits(),
        "valid_for_timing": preflight.verdict == PASS,
        "mps": partition,
        "notes": args.notes,
        "device": device_snapshot(),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out / "thor_memory_speeds.csv"


def summary(path: Path) -> None:
    """Median per test, variant and size: latency in cycles and ns per load, bandwidth GB/s."""
    groups = defaultdict(list)
    for r in csv.DictReader(path.open()):
        groups[(r["test"], r["variant"], int(r["size_bytes"]))].append(r)
    for (test, variant, size), rows in sorted(groups.items()):
        ns = statistics.median(float(r["ns"]) / float(r["count"]) for r in rows)
        clock = statistics.median(float(r["gpu_clock_mhz_before"]) for r in rows)
        label = f"{size // MIB} MiB" if size >= MIB else f"{size // KIB} KiB"
        if test == "chase":
            cycles = statistics.median(float(r["cycles"]) / float(r["count"]) for r in rows)
            print(f"chase  {variant:4} {label:>8}  {cycles:7.1f} cycles  {ns:7.1f} ns/load"
                  f"  clock {clock:.0f} MHz  n={len(rows)}")  # fmt: skip
        else:
            print(f"stream {variant:4} {label:>8}  {1 / ns:7.1f} GB/s"
                  f"  clock {clock:.0f} MHz  n={len(rows)}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("/data/projects/rohan/runs"))
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("--mps-sms", type=int, help="run inside an MPS partition of this many SMs")
    parser.add_argument("--summary", type=Path, help="print medians of a saved CSV; run nothing")
    args = parser.parse_args()
    if args.summary:
        summary(args.summary)
        return
    path = measure(args)
    print(path)
    summary(path)


if __name__ == "__main__":
    main()
