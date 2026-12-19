"""Compare two saved captures: what the viewer's compare view shows, worked out once here.

    uv run python -m visualizer.compare <bundle dir A> <bundle dir B> [--deadline-ms D] [--json]

Every signed difference is B - A, so swapping the captures reverses its sign.
The first traced frame of a capture is left out when there are others (it can be
warmer or colder than the rest), as in the single-capture view.

What is compared, and where each number comes from (SOURCES says it in words):

- frame: the client's send-to-answer time, the deadline D and its origin, and
  misses over the frames used. A frame without an answer counts as a miss.
- GPU: span (first kernel start to last kernel end), busy time (the union of
  kernel intervals, so overlapping streams count once), idle gaps inside the span,
  and, when context switches were recorded, the time other processes held the GPU
  inside the frame and tenant 0's number of time slices.
- kernel families and kernel groups. A group is one kernel name at one launch
  shape (grid blocks, threads per block), so "the same kernel and input shape".
  Times are interval unions per frame, then the median over frames.
- memory, per kernel group: the L2 hit rate from Nsight Compute (a separate
  run, kernel-name scope) and DRAM traffic from nsys GPU metrics (device-wide,
  the samples inside this group's launches). Each is unavailable, with the reason,
  when the capture does not have it. Neither is ever shown as zero.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

SOURCES = {
    "frame_ms": ("client, send to last token (frames.jsonl)", "tenant 0 request"),
    "gpu_span_ms": ("nsys CUDA trace (profile.sqlite, CUPTI kernel rows)", "tenant 0 process"),
    "busy_ms": ("nsys CUDA trace, union of kernel intervals", "tenant 0 process"),
    "idle_ms": ("nsys CUDA trace, no kernel running inside the span", "tenant 0 process"),
    "outside_gpu_ms": ("client time minus GPU span", "tenant 0 request"),
    "tenant0_on_gpu_ms": (
        "nsys --gpuctxsw, union of tenant 0's own time slices inside the frame (time-slicing)",
        "tenant 0 process's GPU contexts",
    ),
    "others_on_gpu_ms": (
        "nsys --gpuctxsw (GPU_CONTEXT_SWITCH_EVENTS), union of other processes' time slices",
        "whole GPU, inside tenant 0's frame",
    ),
    "gpu_slices_tenant0": (
        "nsys --gpuctxsw (GPU_CONTEXT_SWITCH_EVENTS), restore to save",
        "tenant 0 process's GPU contexts",
    ),
    "kernels": ("nsys CUDA trace, kernel launches", "tenant 0 process"),
    "memcpy_mb": ("nsys CUDA trace (CUPTI memcpy rows)", "tenant 0 process"),
}
FRAME_METRICS = list(SOURCES)
NO_GPU_METRICS = (
    "not recorded: DRAM traffic needs nsys SoC metrics, which need root on the Thor "
    "(ERR_NVGPUCTRPERM); capture with --soc-metrics under sudo"
)
SOC_LABELS = {
    "gpu_read": "GPU DRAM read",
    "gpu_write": "GPU DRAM write",
    "dram_read": "all DRAM read",
    "dram_write": "all DRAM write",
}
NO_NCU = (
    "not recorded: no Nsight Compute run on this capture "
    "(visualizer/scripts/ncu_top_kernels.sh, needs root)"
)
DRAM_METRIC = re.compile(r"dram", re.IGNORECASE)


def load(bundle_dir: Path) -> dict:
    return json.loads((Path(bundle_dir) / "bundle.json").read_text())


def median(values: list) -> float | None:
    xs = sorted(v for v in values if v is not None)
    if not xs:
        return None
    mid = len(xs) // 2
    return xs[mid] if len(xs) % 2 else (xs[mid - 1] + xs[mid]) / 2


def union_us(intervals: list[tuple[float, float]]) -> float:
    """Total length of the union of [start, end) intervals."""
    total, until = 0.0, None
    for start, end in sorted(intervals):
        if until is None or start > until:
            total += end - start
            until = end
        elif end > until:
            total += end - until
            until = end
    return total


def intersect_us(a: list[tuple], b: list[tuple]) -> float:
    """Length of (union of a) intersected with (union of b)."""
    events = sorted(
        [(s, 1, 0) for s, _ in a] + [(e, -1, 0) for _, e in a]
        + [(s, 1, 1) for s, _ in b] + [(e, -1, 1) for _, e in b]
    )  # fmt: skip
    depth, total, last = [0, 0], 0.0, None
    for t, step, which in events:
        if last is not None and depth[0] > 0 and depth[1] > 0:
            total += t - last
        depth[which] += step
        last = t
    return total


def own_slices(bundle: dict) -> dict[int, list[tuple]] | None:
    """Per frame, the time slices when tenant 0's context held the GPU (time-slicing only).

    None when context switches were not recorded, or under MPS: there tenant 0 runs
    on its own SMs at the same time as its neighbours, so it never waits for a slice.
    """
    slices = bundle.get("gpu_slices")
    if slices is None or (bundle["meta"].get("sharing") or "").startswith("mps"):
        return None
    out: dict[int, list[tuple]] = defaultdict(list)
    for frame, start, dur, owner in slices["rows"]:
        if slices["owners"][owner]["tenant0"]:
            out[frame].append((start, start + dur))
    return out


def used_frames(bundle: dict) -> list[dict]:
    frames = bundle["frames"]
    return frames[1:] if len(frames) > 1 else frames


def group_key(name: str, blocks: int, threads: int) -> str:
    return f"{name}|{blocks}|{threads}"


def kernel_rows(bundle: dict):
    """Each launch as (frame, start_us, end_us, short name, family, blocks, threads, corr)."""
    k, names = bundle["kernels"], bundle["names"]
    corr = k.get("corr") or [None] * len(k["frame"])
    for i in range(len(k["frame"])):
        name = names[k["name"][i]]
        yield (
            k["frame"][i], k["start_us"][i], k["start_us"][i] + k["dur_us"][i],
            name["short"], name["family"], k["blocks"][i], k["threads"][i], corr[i],
        )  # fmt: skip


def groups(bundle: dict) -> tuple[dict, dict]:
    """Per kernel group and per family: median over used frames of the per-frame union."""
    used = {f["index"] for f in used_frames(bundle)}
    by_group: dict[str, dict] = {}
    group_intervals: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    family_intervals: dict[str, dict[int, list]] = defaultdict(lambda: defaultdict(list))
    for frame, start, end, short, fam, blocks, threads, corr in kernel_rows(bundle):
        if frame not in used:
            continue
        key = group_key(short, blocks, threads)
        g = by_group.setdefault(
            key,
            {"key": key, "name": short, "family": fam, "blocks": blocks, "threads": threads,
             "launches": 0, "launch_us": 0.0, "example": {"frame": frame, "corr": corr}},
        )  # fmt: skip
        g["launches"] += 1
        g["launch_us"] += end - start
        group_intervals[key][frame].append((start, end))
        family_intervals[fam][frame].append((start, end))
    n = len(used)
    own = own_slices(bundle)
    for key, g in by_group.items():
        per_frame = [union_us(group_intervals[key].get(f, [])) / 1e3 for f in sorted(used)]
        g["ms_per_frame"] = round(median(per_frame), 3)
        # time-slicing: the part of that time when tenant 0 actually held the GPU
        g["on_gpu_ms_per_frame"] = (
            None
            if own is None
            else round(
                median(
                    [
                        intersect_us(group_intervals[key].get(f, []), own.get(f, [])) / 1e3
                        for f in sorted(used)
                    ]
                ),
                3,
            )
        )
        g["launches_per_frame"] = round(g["launches"] / n, 2)
        g["mean_launch_ms"] = round(g.pop("launch_us") / g["launches"] / 1e3, 4)
        del g["launches"]
    families = {
        fam: round(median([union_us(per.get(f, [])) / 1e3 for f in sorted(used)]), 3)
        for fam, per in family_intervals.items()
    }
    return by_group, families


def repeat_l2(bundle: dict, key: str) -> dict | None:
    """L2 hit rate of one kernel group from the bundle's Nsight Compute repeats (#19 Step 3).

    Uses the repeats run in the capture's own cell when there are any, else every repeat that
    has the group; several repeats give their mean and each value. Never this capture's own
    launches: ncu runs one llama-mtmd-cli frame in a separate run.
    """
    cell = bundle["meta"].get("cell")
    found = [(r, r["groups"][key]) for r in bundle.get("ncu_repeats") or [] if key in r["groups"]]
    same = [x for x in found if x[0]["cell"] == cell] or found
    values = [g["l2_hit_pct"] for _, g in same if g.get("l2_hit_pct") is not None]
    if not values:
        return None
    first = same[0][0]
    match = (
        "the capture's own cell" if first["cell"] == cell else f"cell {first['cell']}, not {cell}"
    )
    return {
        "value": round(sum(values) / len(values), 1), "values": values,
        "unit": "% L2 sector hits",
        "source": ", ".join(r["source"] for r, _ in same),
        "scope": (
            f"Nsight Compute, {len(same)} separate run(s), one launch of this group in "
            f"llama-mtmd-cli each; {first['mode']} cache; {match}; {first['counter_scope']}"
        ),
    }  # fmt: skip


def group_clock(bundle: dict, group: dict) -> dict | None:
    """GPU clock at the start of the group's launches in the used frames (gpu_clock.csv
    aligned to the trace); None when the capture has no clock samples."""
    k, names = bundle["kernels"], bundle["names"]
    clocks = k.get("gpu_clock_mhz")
    if not clocks:
        return None
    used = {f["index"] for f in used_frames(bundle)}
    values = [
        clocks[i] for i in range(len(k["frame"]))
        if k["frame"][i] in used and clocks[i] is not None
        and group_key(names[k["name"][i]]["short"], k["blocks"][i], k["threads"][i]) == group["key"]
    ]  # fmt: skip
    if not values:
        return None
    below = sum(v < 1386 for v in values)
    return {"median_mhz": median(values), "min_mhz": min(values), "launches": len(values),
            "below_1386": below, "source": bundle["gpu_clock"]["source"]}  # fmt: skip


def memory(bundle: dict, group: dict) -> dict:
    """L2 hit rate (ncu, separate run) and device-wide DRAM traffic for one kernel group."""
    ncu = (bundle.get("ncu") or {}).get(group["name"])
    repeated = repeat_l2(bundle, group["key"])
    if repeated is not None:
        l2 = repeated
    elif ncu and ncu.get("l2_hit_pct") is not None:
        l2 = {
            "value": ncu["l2_hit_pct"], "unit": "% L2 sector hits",
            "source": f"ncu/{group['name']}.raw.csv",
            "scope": f"Nsight Compute, separate run, {ncu['launches']} launch(es) of this kernel "
                     "name; not this capture's launches",
        }  # fmt: skip
    else:
        l2 = {"value": None, "why": NO_NCU}
    if bundle.get("soc_dram"):
        return {"l2_hit": l2, "dram": soc_memory(bundle, group)}
    metrics = bundle.get("gpu_metrics") or {}
    dram_series = {name: series for name, series in metrics.items() if DRAM_METRIC.search(name)}
    if not dram_series:
        return {"l2_hit": l2, "dram": [{"value": None, "why": NO_GPU_METRICS}]}
    t0 = {f["index"]: f["t0_ns"] for f in bundle["frames"]}
    used = {f["index"] for f in used_frames(bundle)}
    windows = [
        (t0[frame] + start * 1e3, t0[frame] + end * 1e3)
        for frame, start, end, short, _, blocks, threads, _ in kernel_rows(bundle)
        if frame in used and group_key(short, blocks, threads) == group["key"]
    ]
    dram = []
    for name, series in sorted(dram_series.items()):
        inside = [v for ts, v in series if any(a <= ts <= b for a, b in windows)]
        dram.append(
            {
                "metric": name,
                "value": round(sum(inside) / len(inside), 3) if inside else None,
                "samples": len(inside),
                "scope": "device-wide (every process on the GPU), samples inside this group's "
                "launches",
                "source": "profile.sqlite GPU_METRICS",
                **({} if inside else {"why": "no sample fell inside these launches"}),
            }
        )
    return {"l2_hit": l2, "dram": dram}


def soc_memory(bundle: dict, group: dict) -> list[dict]:
    """DRAM throughput inside one kernel group's launches (used frames), from the SoC metrics.

    Each launch's mean is weighted by its sample count, so this is the mean of every
    sample that fell inside the group's launches.
    """
    k, names, soc = bundle["kernels"], bundle["names"], bundle["soc_dram"]
    used = {f["index"] for f in used_frames(bundle)}
    rows = [
        i
        for i in range(len(k["frame"]))
        if k["frame"][i] in used
        and group_key(names[k["name"][i]]["short"], k["blocks"][i], k["threads"][i]) == group["key"]
    ]
    out = []
    variants = [(key, "soc_n", "") for key in SOC_LABELS]
    if soc.get("own_slices"):
        variants += [(key, "soc_own_n", "_own") for key in ("gpu_read", "gpu_write")]
    for key, count_col, suffix in variants:
        values, counts = k.get(f"soc_{key}{suffix}"), k.get(count_col)
        if values is None:
            continue
        pairs = [(values[i], counts[i]) for i in rows if values[i] is not None and counts[i]]
        n = sum(c for _, c in pairs)
        covered = sorted({k["frame"][i] for i in rows if values[i] is not None and counts[i]})
        own = suffix == "_own"
        out.append(
            {
                "metric": SOC_LABELS[key] + (", tenant 0's own time slices" if own else ""),
                "value": round(sum(v * c for v, c in pairs) / n, 2) if n else None,
                "unit": soc["unit"],
                "samples": n,
                "frames": covered,
                "frames_used": sorted(used),
                "scope": (
                    "tenant 0's DRAM traffic: samples inside these launches while only tenant "
                    "0's context held the GPU (time-slicing)"
                    if own
                    else "device-wide (every process), samples inside these launches"
                ),
                "source": soc["source"],
                **({} if n else {"why": "no sample fell inside these launches"}),
            }
        )
    return out


def tenant0_on_gpu(bundle: dict, frames: list[dict]) -> float | None:
    """Median over frames of the time tenant 0 held the GPU inside its GPU span."""
    own = own_slices(bundle)
    if own is None:
        return None
    return median(
        [
            intersect_us(own.get(f["index"], []), [(0.0, f["gpu_span_ms"] * 1e3)]) / 1e3
            for f in frames
        ]
    )


def summarize(bundle: dict, deadline_ms: float | None = None) -> dict:
    """One capture's numbers for the compare view; deadline_ms overrides the stored D."""
    meta, frames = bundle["meta"], used_frames(bundle)
    stored = bundle.get("deadline")
    deadline = (
        {"ms": deadline_ms, "origin": (stored or {}).get("origin") or "request send"}
        if deadline_ms
        else stored
    )
    latencies = [f.get("client_latency_ms") for f in frames]
    misses = None
    if deadline:
        misses = sum(1 for x in latencies if x is None or x > deadline["ms"])
    mb = defaultdict(float)
    for row in bundle.get("memcpy", []):
        mb[row[0]] += row[3] / 1e6
    values = {
        "frame_ms": median(latencies),
        "gpu_span_ms": median([f["gpu_span_ms"] for f in frames]),
        # format 1 has no busy_ms; its idle gaps come from the same union, so span - idle
        "busy_ms": median([f.get("busy_ms", f["gpu_span_ms"] - f["idle_ms"]) for f in frames]),
        "idle_ms": median([f["idle_ms"] for f in frames]),
        "outside_gpu_ms": median(
            [
                f["client_latency_ms"] - f["gpu_span_ms"]
                for f in frames
                if f.get("client_latency_ms") is not None
            ]
        ),
        "tenant0_on_gpu_ms": tenant0_on_gpu(bundle, frames),
        "others_on_gpu_ms": median([f.get("others_on_gpu_ms") for f in frames]),
        "gpu_slices_tenant0": median([f.get("gpu_slices_tenant0") for f in frames]),
        "kernels": median([f["kernels"] for f in frames]),
        "memcpy_mb": median([mb.get(f["index"], 0.0) for f in frames]),
    }
    assigned = bundle.get("sms_assigned") or {}
    return {
        "name": meta.get("name"),
        "created": meta.get("created"),
        "sharing": meta.get("sharing") or "timeslice",
        "tenants": meta.get("tenants") or 1,
        "load": meta.get("load") or "none",
        "cuda_trace": meta.get("cuda_trace"),
        "frame_match": (bundle.get("frame_match") or {}).get("method", "order"),
        "period_s": meta.get("period_s"),
        "sms": assigned,
        "gpu": bundle["gpu"]["name"],
        "frames_traced": len(bundle["frames"]),
        "frames_used": [f["index"] for f in frames],
        "latencies_ms": latencies,
        "deadline": deadline,
        "misses": misses,
        "ctx_recorded": bundle.get("gpu_slices") is not None,
        "values": values,
        "warnings": bundle.get("warnings", []),
    }


def delta(a: float | None, b: float | None, digits: int = 3) -> float | None:
    return None if a is None or b is None else round(b - a, digits)


SETTINGS = [
    ("sharing", lambda s: s["sharing"]),
    ("tenants", lambda s: s["tenants"]),
    ("neighbour load", lambda s: s["load"]),
    ("assigned SMs", lambda s: s["sms"].get("sms")),
    ("SM source", lambda s: s["sms"].get("source")),
    ("CUDA trace", lambda s: s["cuda_trace"]),
    ("frames matched by", lambda s: s["frame_match"]),
    ("period (s)", lambda s: s["period_s"]),
    ("deadline (ms)", lambda s: (s["deadline"] or {}).get("ms")),
    ("GPU", lambda s: s["gpu"]),
]


def compare(a: dict, b: dict, deadline_ms: float | None = None) -> dict:
    """Side-by-side numbers for captures A and B; every delta is B - A."""
    sa, sb = summarize(a, deadline_ms), summarize(b, deadline_ms)
    ga, fa = groups(a)
    gb, fb = groups(b)
    frame_rows = [
        {
            "metric": m,
            "a": sa["values"][m],
            "b": sb["values"][m],
            "delta": delta(sa["values"][m], sb["values"][m]),
            "source": SOURCES[m][0],
            "scope": SOURCES[m][1],
        }
        for m in FRAME_METRICS
    ]
    family_rows = [
        {
            "family": fam,
            "a": fa.get(fam),
            "b": fb.get(fam),
            "delta": delta(fa.get(fam), fb.get(fam)),
        }
        for fam in sorted(set(fa) | set(fb))
    ]
    kernel_rows_out = []
    for key in set(ga) | set(gb):
        ka, kb = ga.get(key), gb.get(key)
        base = ka or kb
        kernel_rows_out.append(
            {
                "key": key, "name": base["name"], "family": base["family"],
                "blocks": base["blocks"], "threads": base["threads"],
                "a": ka, "b": kb,
                "delta_ms": delta(ka and ka["ms_per_frame"], kb and kb["ms_per_frame"]),
                "memory": {
                    "a": memory(a, ka) if ka else None,
                    "b": memory(b, kb) if kb else None,
                },
                "clock": {
                    "a": group_clock(a, ka) if ka else None,
                    "b": group_clock(b, kb) if kb else None,
                },
            }
        )  # fmt: skip
    kernel_rows_out.sort(key=lambda r: (r["delta_ms"] is None, -abs(r["delta_ms"] or 0), r["key"]))
    warnings = []
    if sa["cuda_trace"] != sb["cuda_trace"]:
        warnings.append(
            f"different CUDA traces ({sa['cuda_trace']} vs {sb['cuda_trace']}): kernel times "
            "are not comparable, only frame times"
        )
    for side, s in (("A", sa), ("B", sb)):
        if s["sms"].get("agrees") is False:
            warnings.append(f"{side}: MPS and nsys disagree on the SM count ({s['sms']['source']})")
        if "from config" in (s["sms"].get("source") or ""):
            warnings.append(f"{side}: SM count is from the config, not read back")
        if not s["ctx_recorded"]:
            warnings.append(f"{side}: GPU context switches were not recorded in this capture")
        elif s["sharing"].startswith("mps"):
            warnings.append(
                f"{side}: under MPS, clients share the MPS server's context, so GPU time slices "
                "do not show exclusive use; read 'other processes on the GPU' as residency"
            )
        warnings += [f"{side}: {w}" for w in s["warnings"]]
    return {
        "a": sa,
        "b": sb,
        "settings": [
            {"setting": label, "a": get(sa), "b": get(sb), "differs": get(sa) != get(sb)}
            for label, get in SETTINGS
        ],
        "frame": frame_rows,
        "families": family_rows,
        "kernels": kernel_rows_out,
        "warnings": warnings,
    }


def fmt(x, digits: int = 1) -> str:
    if x is None:
        return "unknown"
    return f"{x:+,.{digits}f}" if isinstance(x, float) and digits < 0 else f"{x:,.{digits}f}"


def print_table(result: dict, top: int) -> None:
    a, b = result["a"], result["b"]
    print(f"A: {a['name']}  ({a['sharing']}, {a['sms'].get('sms')} SMs)")
    print(f"B: {b['name']}  ({b['sharing']}, {b['sms'].get('sms')} SMs)")
    for w in result["warnings"]:
        print("warning:", w)
    for side, s in (("A", a), ("B", b)):
        d = s["deadline"]
        if d:
            print(f"{side}: misses {s['misses']} of {len(s['frames_used'])} at D = {d['ms']:g} ms "
                  f"from {d['origin']}")  # fmt: skip
    print(f"\n{'metric':<20}{'A':>12}{'B':>12}{'B - A':>12}")
    for r in result["frame"]:
        print(f"{r['metric']:<20}{fmt(r['a']):>12}{fmt(r['b']):>12}{fmt(r['delta']):>12}")
    print(f"\n{'family (ms/frame)':<20}{'A':>12}{'B':>12}{'B - A':>12}")
    for r in result["families"]:
        print(f"{r['family']:<20}{fmt(r['a']):>12}{fmt(r['b']):>12}{fmt(r['delta']):>12}")
    print(f"\n{'kernel group (ms/frame)':<52}{'A':>10}{'B':>10}{'B - A':>10}")
    for r in result["kernels"][:top]:
        label = f"{r['name'][:36]} {r['blocks']}x{r['threads']}"
        va = r["a"] and r["a"]["ms_per_frame"]
        vb = r["b"] and r["b"]["ms_per_frame"]
        print(f"{label:<52}{fmt(va):>10}{fmt(vb):>10}{fmt(r['delta_ms']):>10}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--deadline-ms", type=float, help="override both captures' D")
    parser.add_argument("--json", action="store_true", help="print the whole result as JSON")
    parser.add_argument("--top", type=int, default=15, help="kernel groups to print")
    args = parser.parse_args()
    result = compare(load(args.a), load(args.b), args.deadline_ms)
    if args.json:
        print(json.dumps(result, indent=1))
    else:
        print_table(result, args.top)


if __name__ == "__main__":
    main()
