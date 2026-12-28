"""How memory latency rises with traffic on this machine, for the CPU and for the GPU.

    uv run python -m harness.memory_curves configs/memory_isolation.toml --out DIR [--repeats 3]

One program follows a chain of dependent loads (the latency of one memory access) while another
streams at one of several rates, from idle to as fast as it can. All four pairs run: CPU or GPU
latency, under CPU or GPU traffic, reading or copying (the method of Mess, arXiv 2405.10170).
The SoC's DRAM counters log the traffic at the same time. The load programs also count the bytes
they move, which is how the counters are calibrated (`calibration` in harness.isolation).

Raw output, one row per window or kernel: curves.csv; dram-NNN.csv per point; points.csv says
which point is which. It needs the machine to itself (`gpuq submit`).
"""

import argparse
import csv
import json
import os
import signal
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

from harness import config as config_module
from harness import gpuq, native
from harness.clocks import PinnedClocks
from harness.dram import DramCounters

# Multiply-adds after each line (CPU) or 16 bytes (GPU): more work, less traffic.
CPU_WORK = (0, 8, 24, 60, 140, 400)
GPU_WORK = (0, 16, 48, 120, 300, 900)
SECONDS = 4.0
COLUMNS = ("point", "victim", "aggressor", "kind", "work", "repeat")


def points(repeats: int) -> list[dict]:
    rows = []
    for repeat in range(repeats):
        for victim in ("cpu", "gpu"):
            rows.append((victim, "none", "none", 0, repeat))
            for aggressor, works in (("cpu", CPU_WORK), ("gpu", GPU_WORK)):
                for kind in ("read", "copy"):
                    rows += [(victim, aggressor, kind, work, repeat) for work in works]
    return [dict(zip(COLUMNS, (i, *row), strict=True)) for i, row in enumerate(rows)]


def commands(point: dict, load_cpus: tuple[int, ...], chase_cpu: int, seconds: float) -> list:
    """The one or two programs of a point: the CPU's and the GPU's part."""
    cpu, gpu = [], []
    if point["victim"] == "cpu":
        cpu += ["--chase-cpu", str(chase_cpu)]
    else:
        gpu += ["--chase", "1"]
    load = ["--kind", point["kind"], "--work", str(point["work"])]
    if point["aggressor"] == "cpu":
        cpu += ["--load-cpus", ",".join(map(str, load_cpus)), *load]
    elif point["aggressor"] == "gpu":
        gpu += load
    programs = []
    for source, args in (("cpu_memory.cpp", cpu), ("gpu_memory.cu", gpu)):
        if args:
            programs.append([str(native.binary(source)), "--seconds", str(seconds), *args])
    return programs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=SECONDS)
    parser.add_argument("--only", type=int, nargs="+", help="these points only (a quick check)")
    parser.add_argument("--current-clocks", action="store_true", help="do not pin the clocks")
    args = parser.parse_args()
    gpuq.require_access()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that the clocks are restored
    config = config_module.load(args.config)
    args.out.mkdir(parents=True)
    os.sched_setaffinity(0, config.sensor.harness_cpus)
    todo = [p for p in points(args.repeats) if args.only is None or p["point"] in args.only]
    with (
        nullcontext() if args.current_clocks else PinnedClocks() as clocks,
        (args.out / "curves.csv").open("w", newline="") as curves,
    ):
        settings = {
            "config_sha256": config.sha256,
            "seconds": args.seconds,
            "load_cpus": config.sensor.cpus,
            "chase_cpu": config.sensor.model_cpus[0],
            "clocks": clocks.info if clocks else {"pinned": False},
        }
        (args.out / "manifest.json").write_text(json.dumps(settings, indent=2) + "\n")
        with (args.out / "points.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(todo)
        curves.write("point,kind,cpu,t_start,t_end,count\n")
        for number, point in enumerate(todo, start=1):
            programs = commands(
                point, config.sensor.cpus, config.sensor.model_cpus[0], args.seconds
            )
            path = args.out / f"dram-{point['point']:03d}.csv"
            with DramCounters(path, 10.0, max_s=args.seconds + 60):
                running = [
                    subprocess.Popen(argv, stdout=subprocess.PIPE, text=True) for argv in programs
                ]
                outputs = [process.communicate(timeout=120)[0] for process in running]
            for process, output in zip(running, outputs, strict=True):
                if process.returncode != 0:
                    raise RuntimeError(f"point {point}: exit status {process.returncode}")
                for line in output.splitlines()[1:]:
                    curves.write(f"{point['point']},{line}\n")
            print(f"{number}/{len(todo)}: {point}", flush=True)
    (args.out / "complete").touch()


if __name__ == "__main__":
    main()
