"""Cache history test (#19 buffer footprint and consumer time, #17 cache history); raw trials.

    uv run python visualizer/scripts/cache_history.py --out DIR [--reps 20] [--allow-busy-gpu]
    uv run python visualizer/scripts/cache_history.py --summary DIR/cache_history.csv

Runs cache_history.cu (see there for one trial): consumer buffer A of 8 MiB, producer reads
N bytes of A ("same") or of an equal-pattern buffer B ("alternate") between a warm read of A
and a timed read of A. N = 0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64 MiB.

Prediction, recorded before the first run (2026-12-19, commit of this file):
- "same": the producer only re-reads A, so A stays in L2: consumer time stays at its L2-hit
  level for every N.
- "alternate": consumer time stays at the L2-hit level while N + 8 MiB fits in the L2's
  effective capacity, then rises toward its DRAM-read time. Step 1 saw load latency rise
  already at 32 MiB (results/2026-12-19-thor-memory-speeds), so the change is predicted
  between N = 16 and 24 MiB, and the time reaches the DRAM level by N = 32 MiB.
- Levels, from Step 1 read bandwidths: 8 MiB at ~1,419 GB/s (L2) is ~5.9 us; at 256 GB/s
  (DRAM) ~33 us. Kernel launch and ramp overhead add a constant; the ratio is the test.

The address trace that #19 asks for is not needed here: the kernels touch exactly the bytes
their arguments name (a grid-stride read of N bytes).
"""

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from harness.device import device_snapshot  # noqa: E402
from harness.preflight import PASS, check_gpu_load  # noqa: E402
from harness.runner import harness_commit  # noqa: E402
from visualizer.capture import gpu_clock_limits  # noqa: E402

SOURCE = Path(__file__).with_suffix(".cu")
BUILD = Path.home() / ".cache" / "lbi-cache-history"
NVCC = "/usr/local/cuda/bin/nvcc"
MIB = 1 << 20
CONSUMER = 8 * MIB
SIZES = [n * MIB for n in (0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 48, 64)]
PREDICTION = (
    "same: flat at the L2-hit level for every N; alternate: flat while N + 8 MiB fits the "
    "effective L2, change between N = 16 and 24 MiB, DRAM level by N = 32 MiB"
)


def build() -> Path:
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    binary = BUILD / f"cache_history-{digest}"
    if not binary.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        subprocess.run([NVCC, "-O3", "-arch=sm_110", "-o", str(binary), str(SOURCE)], check=True)
    return binary


def measure(args) -> Path:
    preflight = check_gpu_load(10.0, 20.0, False)
    loads = preflight.loads()
    if preflight.verdict != PASS and not args.allow_busy_gpu:
        raise SystemExit(f"GPU {preflight.verdict} (peak {max(loads, default=0):g}%); not run")
    out = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-cache-history"
    out.mkdir(parents=True)
    binary = build()
    limits_before = gpu_clock_limits()
    result = subprocess.run(
        [str(binary), str(args.reps), str(CONSUMER), *map(str, SIZES)],
        capture_output=True, text=True,
    )  # fmt: skip
    if result.returncode != 0:
        raise RuntimeError(f"{binary.name} failed:\n{result.stderr}")
    (out / "cache_history.csv").write_text(result.stdout)
    meta = {
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "harness_commit": harness_commit(),
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "binary": binary.name, "reps": args.reps, "consumer_bytes": CONSUMER,
        "n_bytes": SIZES, "prediction": PREDICTION,
        "preflight": {"verdict": preflight.verdict, "peak_pct": max(loads, default=None)},
        "gpu_clock_limits_before": limits_before, "gpu_clock_limits_after": gpu_clock_limits(),
        "valid_for_timing": preflight.verdict == PASS, "notes": args.notes,
        "device": device_snapshot(),
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return out / "cache_history.csv"


def summary(path: Path) -> None:
    """Median consumer time per target and N, with the spread (min-max) over repeats."""
    groups = defaultdict(list)
    for r in csv.DictReader(path.open()):
        groups[(r["target"], int(r["n_bytes"]))].append(float(r["ns"]) / 1e3)
    print(f"{'target':10} {'N MiB':>6} {'median us':>10} {'min':>7} {'max':>7}  n")
    for (target, n), us in sorted(groups.items()):
        print(f"{target:10} {n // MIB:6d} {statistics.median(us):10.2f} {min(us):7.2f} "
              f"{max(us):7.2f}  {len(us)}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("/data/projects/rohan/runs"))
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--allow-busy-gpu", action="store_true")
    parser.add_argument("--notes", default="")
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
