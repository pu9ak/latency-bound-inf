"""Frame-time overhead of each profiling source (#19 Tier 1, #43 step 3), from independent runs.

    uv run python visualizer/scripts/overhead.py --unprofiled <cell dir>... --captures <bundle>...

Modes: unprofiled (harness controller records), nsys (capture), nsys + SoC metrics
(meta soc_metrics), nsys + CUDA memory usage (meta cuda_memory_usage). For each run it uses
the frames after the first (warm), client send to last token. Prints, per mode, each run's
median and its frames' range, and the overhead against unprofiled as the difference of the
mean of the run medians, with the run-to-run range of the medians on both sides. Two runs per
mode give a range, not a confidence interval: say so when quoting it.

Also prints, per run, the frames whose send-to-answer window saw another process's GPU
time slices (captures) or co-tenant GPU processes at send (controller), because the GPU may
have been shared (2026-12-19: yihan's batch).
"""

import argparse
import json
import statistics
from pathlib import Path


def controller_run(cell_dir: Path) -> dict:
    frames, shared = [], []
    for line in (cell_dir / "records.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("t_send") is None or r.get("t_last_token") is None:
            continue
        frames.append((r["req_id"], (r["t_last_token"] - r["t_send"]) * 1e3))
        others = r.get("co_tenants") or []
        if isinstance(others, str):
            others = [others] if others not in ("[]", "") else []
        if others:
            shared.append(r["req_id"])
    return {"mode": "unprofiled", "run": cell_dir.name, "frames": frames, "shared": shared}


def capture_run(bundle_dir: Path) -> dict:
    meta = json.loads((bundle_dir / "meta.json").read_text())
    mode = "nsys"
    if meta.get("soc_metrics"):
        mode = "nsys + SoC metrics"
    elif meta.get("cuda_memory_usage"):
        mode = "nsys + CUDA memory usage"
    frames = [
        (f["i"], f["latency_ms"])
        for f in map(json.loads, (bundle_dir / "frames.jsonl").read_text().splitlines())
        if f.get("latency_ms") is not None
    ]
    bundle = json.loads((bundle_dir / "bundle.json").read_text())
    shared = [f["index"] for f in bundle["frames"] if (f.get("others_on_gpu_ms") or 0) > 0]
    return {"mode": mode, "run": bundle_dir.name, "frames": frames, "shared": shared}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--unprofiled", nargs="*", type=Path, default=[])
    parser.add_argument("--captures", nargs="*", type=Path, default=[])
    args = parser.parse_args()
    runs = [controller_run(d) for d in args.unprofiled] + [capture_run(d) for d in args.captures]
    by_mode: dict[str, list[float]] = {}
    print(f"{'mode':26} {'run':44} {'frames':>6} {'median ms':>10} {'min':>8} {'max':>8}  shared")
    for r in runs:
        warm = [ms for i, ms in r["frames"] if i > 0]
        med = statistics.median(warm)
        by_mode.setdefault(r["mode"], []).append(med)
        print(f"{r['mode']:26} {r['run'][:44]:44} {len(warm):6d} {med:10.1f} {min(warm):8.1f} "
              f"{max(warm):8.1f}  {r['shared'] or '-'}")  # fmt: skip
    base = by_mode.get("unprofiled")
    if not base:
        return
    b = statistics.mean(base)
    print(f"\noverhead against unprofiled (mean of run medians {b:.1f} ms, runs "
          f"{min(base):.1f}-{max(base):.1f}):")  # fmt: skip
    for mode, meds in by_mode.items():
        if mode == "unprofiled":
            continue
        m = statistics.mean(meds)
        print(f"  {mode:26} {m - b:+8.1f} ms ({100 * (m - b) / b:+.2f}%), runs "
              f"{min(meds):.1f}-{max(meds):.1f} ms, n = {len(meds)} runs")  # fmt: skip


if __name__ == "__main__":
    main()
