"""#19 E5 and E6: memory per tenant, frame time and DRAM traffic per capture.

    uv run python visualizer/scripts/tenants_memory.py <bundle dir> [<bundle dir> ...]

For each capture (raw files needed: profile.sqlite with SoC metrics):
- tenants, load, sharing (meta.json);
- GPU memory per process while the tenants ran (meta.json gpu_apps, nvidia-smi), and the sum;
- frame time (client send to last token): median of the frames after the first, and range;
- DRAM throughput, % of peak, mean of the SoC samples inside frames 2-4 (the SoC counters did not
  register tenant 0's traffic in frames 0-1 of the 2026-12-19 captures): all DRAM read and write
  (every source), and GPU read and write. All minus GPU is the other sources (the CPU).
"""

import json
import re
import sqlite3
import statistics
import sys
from pathlib import Path

METRICS = {
    "DRAM Read Throughput [Throughput %]": "all_read",
    "DRAM Write Throughput [Throughput %]": "all_write",
    "GPU Read Throughput [Throughput %]": "gpu_read",
    "GPU Write Throughput [Throughput %]": "gpu_write",
}
FRAMES = (2, 3, 4)


def mib(text: str) -> float | None:
    m = re.match(r"\s*([\d.]+)\s*MiB", text or "")
    return float(m.group(1)) if m else None


def dram(bundle_dir: Path, bundle: dict) -> dict:
    db = sqlite3.connect(f"file:{bundle_dir / 'profile.sqlite'}?mode=ro", uri=True)
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    if "SOC_METRICS" not in tables:
        return {}
    names = dict(db.execute("select metricId, metricName from TARGET_INFO_SOC_METRICS"))
    windows = [
        (f["t0_ns"], f["t0_ns"] + int(f["gpu_span_ms"] * 1e6))
        for f in bundle["frames"] if f["index"] in FRAMES
    ]  # fmt: skip
    out = {}
    for metric_id, name in names.items():
        if name not in METRICS:
            continue
        values = []
        for a, b in windows:
            values += [v for (v,) in db.execute(
                "select value from SOC_METRICS where metricId = ? and timestamp between ? and ?",
                (metric_id, a, b))]  # fmt: skip
        out[METRICS[name]] = (statistics.mean(values), len(values)) if values else (None, 0)
    return out


def main() -> None:
    for bundle_dir in map(Path, sys.argv[1:]):
        meta = json.loads((bundle_dir / "meta.json").read_text())
        bundle = json.loads((bundle_dir / "bundle.json").read_text())
        frames = [json.loads(x) for x in (bundle_dir / "frames.jsonl").read_text().splitlines()]
        warm = [f["latency_ms"] for f in frames if f["i"] > 0 and f.get("latency_ms") is not None]
        apps = meta.get("gpu_apps") or []
        memory = [mib(a["used_memory"]) for a in apps]
        print(f"== {bundle_dir.name}: {meta.get('tenants')} tenant(s), load {meta.get('load')}, "
              f"{meta.get('sharing')}")  # fmt: skip
        print(f"   frame ms: median {statistics.median(warm):.1f}, range {min(warm):.1f}-"
              f"{max(warm):.1f}, {len(warm)} frames")  # fmt: skip
        listed = ", ".join(f"{a['process'].split('/')[-1]} {a['used_memory']}" for a in apps)
        total = sum(m for m in memory if m is not None)
        print(f"   GPU memory: {len(apps)} processes, total {total:.0f} MiB "
              f"({listed or 'not recorded'})")  # fmt: skip
        d = dram(bundle_dir, bundle)
        if not d:
            continue
        row = ", ".join(f"{k} {v:.2f}%" if v is not None else f"{k} unknown"
                        for k, (v, _) in d.items())  # fmt: skip
        n = max(c for _, c in d.values())
        print(f"   DRAM frames {list(FRAMES)}: {row} ({n} samples per metric)")
        all_read, gpu_read = d.get("all_read", (None, 0))[0], d.get("gpu_read", (None, 0))[0]
        if all_read is not None and gpu_read is not None:
            print(f"   non-GPU (CPU) DRAM read: {all_read - gpu_read:.2f}% of peak")


if __name__ == "__main__":
    main()
