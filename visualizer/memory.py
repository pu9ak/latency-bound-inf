"""First memory answers for #19 from saved captures: host pinning, switch-back, DRAM by family.

    uv run python -m visualizer.memory <bundle dir> [<bundle dir> ...]

Reads each capture's bundle.json, and profile.sqlite where a question needs raw
CUDA rows. Prints one section per question; it changes no file.

- E8, host pinning. llama-server pins a host buffer once per frame
  (`cudaHostRegister`) and unpins it (`cudaHostUnregister`). For each frame: how
  long each call takes, whether any kernel ran during the pin, and the GPU gap that
  contains it (last kernel before the pin to the first kernel after it).
- E3, switch-back (time-slicing only). Launches that fit inside one of tenant 0's own
  GPU time slices, split by whether they start in the first `--early-us` of the slice.
  Median duration of the same kernel group early and later. Which launches land early
  is not random, so a difference is an observation, not a cause.
- E2, DRAM by kernel family (captures with --soc-metrics). GPU DRAM read and write as
  % of peak, from the SoC samples inside each family's launches: tenant 0's own
  time slices under time-slicing, the whole device otherwise.
"""

import argparse
import bisect
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path

from visualizer.compare import load, own_slices, used_frames


def host_pins(db: sqlite3.Connection) -> list[dict]:
    """Each cudaHostRegister / cudaHostUnregister call: name, start and end in ns."""
    rows = db.execute(
        """select s.value, r.start, r.end from CUPTI_ACTIVITY_KIND_RUNTIME r
           join StringIds s on s.id = r.nameId
           where s.value like 'cudaHostRegister%' or s.value like 'cudaHostUnregister%'
           order by r.start"""
    ).fetchall()
    return [{"call": name.split("_v")[0], "start": a, "end": b} for name, a, b in rows]


def pin_gap(db: sqlite3.Connection, start: int, end: int) -> dict:
    """Kernel time during [start, end), and the GPU gap around it (kernels of any stream)."""
    busy, launches = db.execute(
        "select coalesce(sum(min(end, ?) - max(start, ?)), 0), count(*) "
        "from CUPTI_ACTIVITY_KIND_KERNEL where end > ? and start < ?",
        (end, start, start, end),
    ).fetchone()
    before = db.execute(
        "select max(end) from CUPTI_ACTIVITY_KIND_KERNEL where end <= ?", (start,)
    ).fetchone()[0]
    after = db.execute(
        "select min(start) from CUPTI_ACTIVITY_KIND_KERNEL where start >= ?", (end,)
    ).fetchone()[0]
    gap = None if before is None or after is None else (after - before) / 1e6
    return {"kernels_during": launches, "busy_ms": busy / 1e6, "gap_ms": gap}


def e8(bundle_dir: Path, bundle: dict) -> list[str]:
    path = bundle_dir / "profile.sqlite"
    if not path.exists():
        return ["E8: no profile.sqlite here (raw files kept elsewhere)"]
    db = sqlite3.connect(path)
    calls = host_pins(db)
    lines = ["E8 host pinning (one row per frame; times in ms)"]
    lines.append(f"  {'frame':>5} {'pin':>7} {'unpin':>7} {'pin at':>9} {'kernels':>8} "
                 f"{'GPU gap':>8} {'idle in frame':>14} {'outside GPU':>12}")  # fmt: skip
    for f in bundle["frames"]:
        t0, t_end = f["t0_ns"], f["t0_ns"] + f["gpu_span_ms"] * 1e6
        mine = [c for c in calls if t0 <= c["start"] <= t_end]
        pin = next((c for c in mine if c["call"] == "cudaHostRegister"), None)
        unpin = next((c for c in mine if c["call"] == "cudaHostUnregister"), None)
        if pin is None:
            lines.append(f"  {f['index']:>5} no pin inside the GPU span")
            continue
        gap = pin_gap(db, pin["start"], pin["end"])
        outside = (
            f["client_latency_ms"] - f["gpu_span_ms"]
            if f.get("client_latency_ms") is not None
            else None
        )
        lines.append(
            f"  {f['index']:>5} {(pin['end'] - pin['start']) / 1e6:>7.3f} "
            f"{(unpin['end'] - unpin['start']) / 1e6 if unpin else float('nan'):>7.3f} "
            f"{(pin['start'] - t0) / 1e6:>9.1f} {gap['kernels_during']:>8} "
            f"{gap['gap_ms']:>8.2f} {f['idle_ms']:>14.2f} "
            f"{outside if outside is not None else float('nan'):>12.1f}"
        )
    lines.append(
        "  pin at = ms after the frame's first kernel; GPU gap = last kernel before the pin"
    )
    lines.append("  to first kernel after it; kernels = launches running during the pin")
    return lines


def switch_back(bundle: dict, early_us: float = 100.0, minimum: int = 20) -> list[dict]:
    """Per kernel group: launches inside one tenant-0 slice, early in the slice or later."""
    own = own_slices(bundle)
    if own is None:
        return []
    k, names = bundle["kernels"], bundle["names"]
    used = {f["index"] for f in used_frames(bundle)}
    starts = {frame: [a for a, _ in sorted(own[frame])] for frame in own}
    ordered = {frame: sorted(own[frame]) for frame in own}
    split: dict[tuple, dict[str, list]] = defaultdict(lambda: {"early": [], "late": []})
    for i in range(len(k["frame"])):
        frame = k["frame"][i]
        if frame not in used or frame not in ordered:
            continue
        s, e = k["start_us"][i], k["start_us"][i] + k["dur_us"][i]
        j = bisect.bisect_right(starts[frame], s) - 1
        if j < 0:
            continue
        a, b = ordered[frame][j]
        if e > b:  # the launch outlived the slice: its time includes other tenants' turns
            continue
        key = (names[k["name"][i]]["short"], k["blocks"][i], k["threads"][i])
        split[key]["early" if s - a < early_us else "late"].append(k["dur_us"][i])
    rows = []
    for (name, blocks, threads), parts in split.items():
        if len(parts["early"]) < minimum or len(parts["late"]) < minimum:
            continue
        early, late = statistics.median(parts["early"]), statistics.median(parts["late"])
        rows.append(
            {"name": name, "blocks": blocks, "threads": threads,
             "early_n": len(parts["early"]), "late_n": len(parts["late"]),
             "early_us": early, "late_us": late, "ratio": early / late if late else None,
             "extra_ms": (early - late) * len(parts["early"]) / 1e3}
        )  # fmt: skip
    rows.sort(key=lambda r: -(r["early_n"] + r["late_n"]))
    return rows


def e3(bundle: dict, early_us: float) -> list[str]:
    rows = switch_back(bundle, early_us)
    if not rows:
        return ["E3: not time-sliced, no context switches recorded, or too few launches"]
    lines = [f"E3 switch-back: launches inside one tenant-0 slice, started in the first "
             f"{early_us:g} us (early) or later (late); used frames"]  # fmt: skip
    lines.append(f"  {'kernel group':<36} {'early n':>7} {'med us':>8} {'late n':>7} "
                 f"{'med us':>8} {'ratio':>6} {'extra ms':>9}")  # fmt: skip
    for r in rows:
        label = f"{r['name'][:26]} {r['blocks']}x{r['threads']}"
        lines.append(f"  {label:<36} {r['early_n']:>7} {r['early_us']:>8.1f} {r['late_n']:>7} "
                     f"{r['late_us']:>8.1f} {r['ratio']:>6.2f} {r['extra_ms']:>9.3f}")  # fmt: skip
    total = sum(r["extra_ms"] for r in rows)
    lines.append(f"  extra ms = (early median - late median) x early launches; sum {total:.3f} ms")
    lines.append(f"  over {len(used_frames(bundle))} used frames")
    return lines


def dram_by_family(bundle: dict) -> list[dict]:
    """Sample-weighted GPU DRAM read and write (% of peak) inside each family's launches."""
    soc = bundle.get("soc_dram")
    if not soc:
        return []
    k, names = bundle["kernels"], bundle["names"]
    suffix, counts = ("_own", "soc_own_n") if soc.get("own_slices") else ("", "soc_n")
    used = {f["index"] for f in used_frames(bundle)}
    acc: dict[str, dict] = defaultdict(lambda: {"read": 0.0, "write": 0.0, "n": 0})
    for i in range(len(k["frame"])):
        n = k[counts][i]
        read, write = k[f"soc_gpu_read{suffix}"][i], k[f"soc_gpu_write{suffix}"][i]
        if k["frame"][i] not in used or not n or read is None or write is None:
            continue
        a = acc[names[k["name"][i]]["family"]]
        a["read"] += read * n
        a["write"] += write * n
        a["n"] += n
    scope = "tenant 0's own time slices" if suffix else "device-wide (every process)"
    return [
        {"family": fam, "read_pct": a["read"] / a["n"], "write_pct": a["write"] / a["n"],
         "samples": a["n"], "scope": scope}
        for fam, a in sorted(acc.items(), key=lambda x: -x[1]["n"])
    ]  # fmt: skip


def e2(bundle: dict) -> list[str]:
    rows = dram_by_family(bundle)
    if not rows:
        return ["E2: no SoC DRAM samples in this capture (capture with --soc-metrics)"]
    lines = [f"E2 GPU DRAM by kernel family, % of peak, {rows[0]['scope']}"]
    lines.append(f"  {'family':<16} {'read':>7} {'write':>7} {'samples':>9}")
    for r in rows:
        lines.append(f"  {r['family']:<16} {r['read_pct']:>7.2f} {r['write_pct']:>7.2f} "
                     f"{r['samples']:>9}")  # fmt: skip
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--early-us", type=float, default=100.0)
    args = parser.parse_args()
    for bundle_dir in args.bundles:
        bundle = load(bundle_dir)
        meta = bundle["meta"]
        print(f"== {bundle_dir.name}: {meta.get('sharing')}, {meta.get('load')} neighbours, "
              f"{(bundle.get('sms_assigned') or {}).get('sms')} SMs")  # fmt: skip
        for section in (e8(bundle_dir, bundle), e3(bundle, args.early_us), e2(bundle)):
            print("\n".join(section))
        print()


if __name__ == "__main__":
    main()
