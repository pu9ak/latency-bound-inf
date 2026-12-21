"""One kernel group, one row per traced frame, as CSV: the per-frame values behind a comparison.

    uv run python visualizer/scripts/kernel_by_frame.py --kernel 'flash_attn_tile|4096|256' \
        <bundle dir> [<bundle dir> ...] > by-frame.csv

visualizer.compare reports the median over used frames (time) or the sample-weighted mean
(DRAM). This prints the frame-by-frame values those summaries come from, so a reader can
see the spread. Columns:

- capture, frame, used: `used` is false for the first frame when a capture has several
  (compare leaves it out).
- frame_ms: client send to last token. tenant0_on_gpu_ms, others_on_gpu_ms: time
  slices inside the frame's GPU span when tenant 0's / another process's context held
  the GPU (time-slicing; empty under MPS or with no context-switch trace).
- launches, kernel_ms: the group's launches in the frame and the union of their intervals.
  kernel_on_gpu_ms: the part of kernel_ms inside tenant 0's own slices.
- gpu_dram_read, gpu_dram_write, dram_samples: SoC GPU DRAM throughput (% of peak),
  sample-weighted mean over the group's launches in this frame, device-wide.
  own_read, own_write, own_samples: the same, only samples inside tenant 0's own slices.
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from visualizer.compare import group_key, intersect_us, load, own_slices, union_us, used_frames


def weighted(values: list, counts: list, rows: list[int]) -> tuple[float | None, int]:
    if values is None or counts is None:
        return None, 0
    pairs = [(values[i], counts[i]) for i in rows if values[i] is not None and counts[i]]
    n = sum(c for _, c in pairs)
    return (round(sum(v * c for v, c in pairs) / n, 3) if n else None), n


def rows_for(bundle_dir: Path, kernel: str) -> list[dict]:
    bundle = load(bundle_dir)
    k, names = bundle["kernels"], bundle["names"]
    used = {f["index"] for f in used_frames(bundle)}
    own = own_slices(bundle)
    launches: dict[int, list[int]] = defaultdict(list)
    for i in range(len(k["frame"])):
        if group_key(names[k["name"][i]]["short"], k["blocks"][i], k["threads"][i]) == kernel:
            launches[k["frame"][i]].append(i)
    out = []
    for f in bundle["frames"]:
        idx = launches.get(f["index"], [])
        spans = [(k["start_us"][i], k["start_us"][i] + k["dur_us"][i]) for i in idx]
        mine = None if own is None else own.get(f["index"], [])
        read, n = weighted(k.get("soc_gpu_read"), k.get("soc_n"), idx)
        write, _ = weighted(k.get("soc_gpu_write"), k.get("soc_n"), idx)
        own_read, own_n = weighted(k.get("soc_gpu_read_own"), k.get("soc_own_n"), idx)
        own_write, _ = weighted(k.get("soc_gpu_write_own"), k.get("soc_own_n"), idx)
        on_gpu = None if mine is None else round(intersect_us(spans, mine) / 1e3, 1)
        out.append(
            {
                "capture": bundle_dir.name,
                "frame": f["index"],
                "used": f["index"] in used,
                "frame_ms": round(f["client_latency_ms"], 1)
                if f.get("client_latency_ms") is not None
                else None,
                "tenant0_on_gpu_ms": None if mine is None else round(union_us(mine) / 1e3, 1),
                "others_on_gpu_ms": None if own is None else f.get("others_on_gpu_ms"),
                "launches": len(idx),
                "kernel_ms": round(union_us(spans) / 1e3, 1),
                "kernel_on_gpu_ms": on_gpu,
                "gpu_dram_read": read,
                "gpu_dram_write": write,
                "dram_samples": n,
                "own_read": own_read,
                "own_write": own_write,
                "own_samples": own_n,
            }
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--kernel", required=True, help="group key NAME|BLOCKS|THREADS")
    args = parser.parse_args()
    rows = [r for b in args.bundles for r in rows_for(b, args.kernel)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
