"""Turn one capture into `bundle.json`: everything the viewer needs, nothing it doesn't.

    uv run python -m visualizer.bundle <bundle dir>

Reads `profile.sqlite` (the nsys export), `frames.jsonl` (the client's view of
each frame) and `meta.json`, plus `ncu/*.csv` if Nsight Compute has been run on
the bundle (visualizer/scripts/ncu_top_kernels.sh). Rebuilding is safe: the raw
files are never changed.

What goes in:

- gpu: name, SMs, limits per SM (for the wave model), memory bandwidth.
- sms_assigned: the SMs the measured tenant could use. For an MPS partition
  this is the count MPS reported (`lspart`) when the capture made it, carried
  from meta.json, checked against the SM count nsys saw inside the partition
  (a mismatch is a warning); otherwise the whole GPU. The wave model uses it.
- frames: client latency, engine time, GPU span, busy time (the union of kernel
  intervals, so overlapping streams count once), kernel time, idle gaps, time per
  kernel family and per stream, and how the GPU's time slices fell in the frame.
- deadline: D and its time origin, if the capture was given one. Hit or miss is
  worked out by the viewer from client latency, so D can be changed afterwards.
- kernels: one row per kernel launch, columnar, times in µs from the frame's
  first kernel. Blocks per SM come from a simple occupancy model (registers,
  shared memory, warps, block limit), so waves = blocks / (SMs x blocks per SM)
  is an estimate, not a measurement. It is labelled as such in the viewer.
- names: short name, full name and family for each kernel name.
- streams: what runs on each stream. The stream that runs the patch embedding
  (`im2col`) is the vision encoder; the others are the language model.
- gpu_slices: the GPU's time slices that overlap a frame, from nsys --gpuctxsw.
  That trace is system-wide: it records every process's GPU contexts. A slice runs
  from a context's restore to its save. Each slice is tenant 0's (its process ran
  the traced kernels) or another process's, named. None when the capture did not
  record context switches. Per frame: tenant 0's slices, and the time other
  processes held the GPU inside the frame (union of their slices).
- memcpy rows, and the DRAM series of the GPU metrics if the capture had them
  (needs root; on the Thor the GPU metric set has none).
- soc_dram: DRAM throughput from nsys --soc-metrics (t264, needs root), as % of
  peak sustained, sampled every ~30 us at the memory controller: device scope.
  The raw samples stay in profile.sqlite. The bundle keeps, per kernel launch,
  the mean of the samples inside it (all samples, and for time-slicing the
  samples inside tenant 0's own time slices, when only its context held the GPU),
  and 1 ms means per frame for the timeline.
- ncu: per kernel name, the raw metrics and stall reasons, if present.
"""

import argparse
import csv
import json
import math
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from visualizer import ncu as ncu_module
from visualizer import telemetry as telemetry_module

FORMAT = 2  # 2 adds busy_ms, gpu_slices, deadline and the kernels' correlation IDs
FRAME_GAP_NS = 300_000_000  # kernels further apart than this belong to different frames
CTX_SAVE_END, CTX_RESTORE_START = 7, 8  # ENUM_GPU_CTX_SWITCH

# Kernel families, first match wins. "copy / convert" is pure data movement on the GPU.
# llama.cpp names first, then PyTorch's (Stack B): nvjet_* is cuBLAS's matmul on sm_110,
# flash_fwd_* PyTorch's flash attention, *elementwise_kernel its pointwise ops.
FAMILIES = [
    ("attention", r"flash_attn|flash_fwd|fmha|attn|soft_?max"),
    ("matmul", r"mul_mat|gemm|gemv|cutlass|cublas|xmma|nvjet|splitKreduce|convolve|^Kernel2$"),
    ("normalization", r"norm"),
    (
        "copy / convert",
        r"cpy|[cC]opy|convert|set_rows|get_rows|im2col|transpose|concat|CatArray|dup|cont",
    ),
    ("quantize", r"quantize"),
    ("elementwise", r"elementwise|bin_bcast|unary|scal|add|mul|gelu|silu|rope|clamp|pad"),
]  # anything else (PyTorch's reduce_kernel, ...) is "other": the viewer has 7 family colours


def family(name: str) -> str:
    for label, pattern in FAMILIES:
        if re.search(pattern, name):
            return label
    return "other"


def blocks_per_sm(gpu: dict, threads: int, regs: int, smem: int) -> int:
    """Resident blocks per SM from warps, registers, shared memory and the block limit."""
    warps = math.ceil(threads / gpu["threads_per_warp"])
    limits = [gpu["max_blocks_per_sm"], gpu["max_warps_per_sm"] // max(1, warps)]
    if regs:
        regs_per_warp = math.ceil(regs * gpu["threads_per_warp"] / 256) * 256
        limits.append(gpu["max_registers_per_sm"] // (regs_per_warp * warps))
    if smem:
        limits.append(gpu["max_shmem_per_sm"] // (smem + 1024))  # 1 KB reserved per block
    return max(1, min(limits))


def read_gpu(db: sqlite3.Connection) -> dict:
    row = db.execute(
        """select name, smCount, clockRate, memoryBandwidth, l2CacheSize, maxWarpsPerSm,
           maxRegistersPerSm, maxShmemPerSm, maxBlocksPerSm, threadsPerWarp, computeMajor,
           computeMinor from TARGET_INFO_GPU limit 1"""
    ).fetchone()
    keys = [
        "name", "sms", "clock_hz", "memory_bandwidth_bps", "l2_bytes", "max_warps_per_sm",
        "max_registers_per_sm", "max_shmem_per_sm", "max_blocks_per_sm", "threads_per_warp",
        "cc_major", "cc_minor",
    ]  # fmt: skip
    return dict(zip(keys, row, strict=True))


def sms_assigned(meta: dict, gpu: dict) -> dict:
    """The measured tenant's SMs: the MPS partition size, or the whole GPU.

    The harness's `sms_verified` is MPS's own accounting (`lspart`), not a
    measurement. Inside a partition nsys reports the partition's SMs as the
    GPU's, which is what the tenant's CUDA context saw: an independent check.
    `agrees` says whether the two match (None when there is nothing to compare).
    The whole-GPU total comes from the harness's `lspart` when it has one.
    """
    tenancy = meta.get("tenancy") or {}
    seen = gpu["sms"]  # by the tenant's own CUDA context, through nsys
    if meta.get("sharing") != "mps-partitioned" and not tenancy.get("sms_verified"):
        return {"sms": seen, "of": seen, "source": "whole GPU, no partition", "agrees": None}
    if tenancy.get("sms_verified"):
        sms, of, label = tenancy["sms_verified"][0], tenancy.get("gpu_sms"), "MPS lspart"
    elif tenancy.get("sms_per_tenant"):  # a capture made before the read-back existed
        # The equal split the harness computed; the whole GPU's count is unknown here.
        sms, of, label = tenancy["sms_per_tenant"], None, "from config (not read back)"
    else:
        return {"sms": None, "of": None, "source": "MPS partition, size not recorded",
                "agrees": None}  # fmt: skip
    agrees = sms == seen
    check = "nsys agrees" if agrees else f"nsys saw {seen} SMs"
    return {"sms": sms, "of": of, "source": f"MPS partition, {label}; {check}", "agrees": agrees}


def read_kernels(db: sqlite3.Connection) -> list[tuple]:
    tables = {row[0] for row in db.execute("select name from sqlite_master where type = 'table'")}
    if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
        raise ValueError(
            "the nsys report has no kernels (no CUPTI_ACTIVITY_KIND_KERNEL table); "
            "see its DIAGNOSTIC_EVENT table for why"
        )
    return db.execute(
        """select k.start, k.end, s.value, d.value, k.streamId, k.graphId,
                  k.gridX * k.gridY * k.gridZ, k.blockX * k.blockY * k.blockZ,
                  k.registersPerThread, k.staticSharedMemory + k.dynamicSharedMemory,
                  k.correlationId
           from CUPTI_ACTIVITY_KIND_KERNEL k
           join StringIds s on s.id = k.shortName
           join StringIds d on d.id = k.demangledName
           order by k.start"""
    ).fetchall()


def read_memcpy(db: sqlite3.Connection) -> list[tuple]:
    return db.execute(
        "select start, end, bytes, copyKind, streamId "
        "from CUPTI_ACTIVITY_KIND_MEMCPY order by start"
    ).fetchall()


def read_gpu_metrics(db: sqlite3.Connection) -> dict | None:
    """The DRAM series of the sampled GPU metrics, if the capture recorded any.

    Only DRAM-named metrics are kept: all of them would make the bundle hundreds
    of MB (they stay in profile.sqlite). The Thor's GPU metric set has no DRAM metric.
    """
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    if "GPU_METRICS" not in tables:
        return None
    names = dict(db.execute("select metricId, metricName from TARGET_INFO_GPU_METRICS"))
    keep = {i: n for i, n in names.items() if re.search("dram", n, re.IGNORECASE)}
    series: dict[str, list] = defaultdict(list)
    if keep:
        marks = ",".join("?" * len(keep))
        for ts, metric, value in db.execute(
            f"select timestamp, metricId, value from GPU_METRICS where metricId in ({marks})",
            list(keep),
        ):
            series[keep[metric]].append((ts, value))
    return dict(series)


SOC_DRAM = {
    "GPU Read Throughput [Throughput %]": "gpu_read",
    "GPU Write Throughput [Throughput %]": "gpu_write",
    "DRAM Read Throughput [Throughput %]": "dram_read",
    "DRAM Write Throughput [Throughput %]": "dram_write",
}
SOC_SOURCE = (
    "nsys --soc-metrics, set t264 (profile.sqlite SOC_METRICS): "
    "mcc__dram_throughput_srcnode_{gpu,all}_op_{read,write}.avg.pct_of_peak_sustained_elapsed"
)


def read_soc_dram(db: sqlite3.Connection) -> dict[str, tuple] | None:
    """DRAM throughput series from the SoC metrics: key -> (timestamps ns, % of peak)."""
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    if "SOC_METRICS" not in tables:
        return None
    ids = {
        metric: SOC_DRAM[name]
        for metric, name in db.execute("select metricId, metricName from TARGET_INFO_SOC_METRICS")
        if name in SOC_DRAM
    }
    out = {}
    for metric, key in ids.items():
        rows = np.array(
            db.execute(
                "select timestamp, value from SOC_METRICS where metricId = ? order by timestamp",
                (metric,),
            ).fetchall(),
            dtype=np.int64,
        ).reshape(-1, 2)
        out[key] = (rows[:, 0], rows[:, 1].astype(float))
    return out


def window_means(ts, values, starts, ends, weight=None) -> tuple[list, list]:
    """Mean of the samples with start <= t < end for each window, and how many there were.

    `weight` (0 or 1 per sample) keeps only some samples. No sample: None, never 0.
    """
    w = np.ones_like(values) if weight is None else weight
    csum = np.concatenate([[0.0], np.cumsum(values * w)])
    ccount = np.concatenate([[0.0], np.cumsum(w)])
    lo = np.searchsorted(ts, starts, "left")
    hi = np.searchsorted(ts, ends, "left")
    counts = ccount[hi] - ccount[lo]
    sums = csum[hi] - csum[lo]
    means = [round(float(s / c), 2) if c else None for s, c in zip(sums, counts, strict=True)]
    return means, [int(c) for c in counts]


def inside(ts, intervals: list[tuple[int, int]]):
    """1.0 for each timestamp inside one of the (merged) intervals, else 0.0."""
    merged: list[list[int]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    if not merged:
        return np.zeros(len(ts))
    starts = np.array([m[0] for m in merged])
    ends = np.array([m[1] for m in merged])
    idx = np.searchsorted(starts, ts, "right") - 1
    ok = idx >= 0
    return (ok & (ts < ends[np.clip(idx, 0, None)])).astype(float)


def global_pid(value: int) -> int:
    """The OS process ID inside an nsys globalPid."""
    return (value >> 24) & 0xFFFFFF


def read_gpu_slices(db: sqlite3.Connection) -> list[tuple[int, int, int]] | None:
    """The GPU's time slices as (start, end, pid): a context's restore to its next save.

    nsys --gpuctxsw records, for every process's GPU contexts, a restore when a
    context gets the GPU and a save when it gives it up. None if not recorded.
    """
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    if "GPU_CONTEXT_SWITCH_EVENTS" not in tables:
        return None
    slices, restored_at = [], {}
    for tag, context, pid, ts in db.execute(
        "select tag, contextId, globalPid, timestamp from GPU_CONTEXT_SWITCH_EVENTS "
        "order by timestamp, seqNo"
    ):
        key = (pid, context)
        if tag == CTX_RESTORE_START:
            restored_at[key] = ts
        elif tag == CTX_SAVE_END and key in restored_at:
            slices.append((restored_at.pop(key), ts, global_pid(pid)))
    return slices


def slice_owners(db: sqlite3.Connection, slices: list[tuple]) -> list[dict]:
    """Each process that held a slice: its PID, name, and whether it ran the traced kernels."""
    tenant0 = {
        global_pid(row[0])
        for row in db.execute("select distinct globalPid from CUPTI_ACTIVITY_KIND_KERNEL")
    }
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    names = dict(db.execute("select pid, name from PROCESSES")) if "PROCESSES" in tables else {}
    pids = sorted({pid for _, _, pid in slices}, key=lambda pid: (pid not in tenant0, pid))
    return [
        {"pid": pid, "name": Path(names.get(pid, "unknown")).name, "tenant0": pid in tenant0}
        for pid in pids
    ]


def union_ns(intervals: list[tuple[int, int]]) -> int:
    total, until = 0, None
    for start, end in sorted(intervals):
        if until is None or start > until:
            total += end - start
            until = end
        elif end > until:
            total += end - until
            until = end
    return total


def split_frames(kernels: list[tuple]) -> list[list[tuple]]:
    if not kernels:  # a trace with no kernels has no frames
        return []
    frames, current = [], [kernels[0]]
    for previous, kernel in zip(kernels, kernels[1:], strict=False):
        if kernel[0] - previous[1] > FRAME_GAP_NS:
            frames.append(current)
            current = []
        current.append(kernel)
    frames.append(current)
    return frames


MARKER = "frameglass frame "  # NVTX range name prefix, followed by the frame index


def session_start_ns(db: sqlite3.Connection) -> int | None:
    """nsys session start on the target's system clock (CLOCK_MONOTONIC), or None."""
    try:
        row = db.execute("select systemClockNs from TARGET_INFO_SESSION_START_TIME").fetchone()
    except sqlite3.Error:
        return None
    return row[0] if row else None


def marker_windows(db: sqlite3.Connection) -> dict[int, tuple[int, int]] | None:
    """NVTX ranges "frameglass frame <i>" that the measured process wrote around each frame."""
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    if "NVTX_EVENTS" not in tables:
        return None
    rows = db.execute(
        "select n.start, n.end, coalesce(n.text, s.value) from NVTX_EVENTS n "
        "left join StringIds s on s.id = n.textId where n.end is not null"
    ).fetchall()
    out = {}
    for start, end, text in rows:
        if text and text.startswith(MARKER) and text[len(MARKER) :].isdigit():
            out[int(text[len(MARKER) :])] = (start, end)
    return out or None


def time_windows(db: sqlite3.Connection, client: list[dict]) -> dict[int, tuple[int, int]] | None:
    """Each frame's send to finish on the trace clock, from the client's CLOCK_MONOTONIC times."""
    base = session_start_ns(db)
    if base is None:
        return None
    out = {}
    for f in client:
        a, b = f.get("t_send_monotonic_s"), f.get("t_done_monotonic_s")
        if a is None or b is None:
            return None
        out[f["i"]] = (round(a * 1e9) - base, round(b * 1e9) - base)
    return out or None


def match_frames(kernels: list[tuple], windows: dict[int, tuple[int, int]]) -> tuple[list, int]:
    """Kernels whose start falls in a frame's window belong to that frame; the rest are counted.
    Returns the frames in index order (a frame with no kernel is left out) and the leftovers."""
    frames: dict[int, list] = defaultdict(list)
    outside = 0
    ordered = sorted(windows.items(), key=lambda x: x[1][0])
    for kernel in kernels:
        hit = next((i for i, (a, b) in ordered if a <= kernel[0] <= b), None)
        if hit is None:
            outside += 1
        else:
            frames[hit].append(kernel)
    return [frames[i] for i in sorted(frames)], outside


def label_streams(kernels: list[tuple], engine: str = "llama") -> dict[int, str]:
    """llama.cpp: the stream that runs im2col is the vision encoder, the rest the language
    model (a rule, not a fact from the model). Other engines: the stream number."""
    streams = {k[4] for k in kernels}
    if engine != "llama":
        return {s: f"stream {s}" for s in streams}
    vision = {k[4] for k in kernels if k[2].startswith("im2col")}
    return {s: ("vision encoder" if s in vision else "language model") for s in streams}


def overlap_ns(a0: int, a1: int, b0: int, b1: int) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def idle_ns(frame: list[tuple]) -> int:
    """Time inside the frame's span when no kernel was running on any stream."""
    busy_until, idle = frame[0][0], 0
    for kernel in frame:
        if kernel[0] > busy_until:
            idle += kernel[0] - busy_until
        busy_until = max(busy_until, kernel[1])
    return idle


TIME_TO_US = {"nsecond": 1e-3, "ns": 1e-3, "usecond": 1.0, "us": 1.0, "msecond": 1e3, "ms": 1e3}
HZ_TO_MHZ = {"hz": 1e-6, "Hz": 1e-6, "khz": 1e-3, "Mhz": 1.0, "MHz": 1.0, "Ghz": 1e3, "GHz": 1e3}
STALL_PREFIX = "smsp__pcsamp_warps_issue_stalled_"
PIPE_METRIC = re.compile(r"^sm__inst_executed_pipe_([a-z_]+)\.avg\.pct_of_peak_sustained_active$")


def summarize_ncu(header: list[str], units: list[str], data: list[list[str]]) -> dict:
    """The few ncu numbers the viewer shows, averaged over the profiled launches.

    Stall reasons are shares of all warp samples (each sample is one warp at one
    moment, and the reason it could not issue, or `selected` if it issued).
    """
    column = {name: i for i, name in enumerate(header)}

    def values(name: str) -> list[float]:
        if name not in column:
            return []
        out = []
        for row in data:
            try:
                out.append(float(row[column[name]].replace(",", "")))
            except ValueError:
                pass
        return out

    def mean(name: str, scale: float = 1.0) -> float | None:
        xs = values(name)
        return round(sum(xs) / len(xs) * scale, 3) if xs else None

    def unit(name: str) -> str:
        return units[column[name]] if name in column else ""

    stalls = {
        name.removeprefix(STALL_PREFIX): sum(values(name))
        for name in header
        if name.startswith(STALL_PREFIX) and not name.endswith("_not_issued")
    }
    samples = sum(stalls.values()) or 1.0
    pipes = {m.group(1): mean(name) for name in header if (m := PIPE_METRIC.match(name))}
    l2_sectors = mean("lts__t_sectors.sum")
    return {
        "launches": len(data),
        "grid_blocks": values("launch__grid_size"),
        "time_us": mean(
            "gpu__time_duration.sum", TIME_TO_US.get(unit("gpu__time_duration.sum"), 1)
        ),
        "clock_mhz": mean(
            "gpc__cycles_elapsed.avg.per_second",
            HZ_TO_MHZ.get(unit("gpc__cycles_elapsed.avg.per_second"), 1),
        ),
        "sm_pct": mean("sm__throughput.avg.pct_of_peak_sustained_elapsed"),
        "memory_pct": mean("gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"),
        "occupancy_pct": mean("sm__warps_active.avg.pct_of_peak_sustained_active"),
        "theoretical_occupancy_pct": mean("sm__maximum_warps_per_active_cycle_pct"),
        "waves": mean("launch__waves_per_multiprocessor"),
        "occupancy_limits": {
            limit: mean(f"launch__occupancy_limit_{limit}")
            for limit in ("blocks", "registers", "shared_mem", "warps")
        },
        "issue_active_pct": mean("smsp__issue_active.avg.pct_of_peak_sustained_active"),
        "warp_cycles_per_instruction": mean("smsp__average_warp_latency_per_inst_issued.ratio"),
        "l1_hit_pct": mean("l1tex__t_sector_hit_rate.pct"),
        "l2_hit_pct": mean("lts__t_sector_hit_rate.pct"),
        "l2_mb": round(l2_sectors * 32 / 1e6, 1) if l2_sectors is not None else None,
        "tensor_hmma_pct": mean(
            "sm__inst_executed_pipe_tensor_subpipe_hmma.avg.pct_of_peak_sustained_active"
        ),
        "pipes_pct": dict(sorted(((p, v) for p, v in pipes.items() if v), key=lambda x: -x[1])),
        "stalls_pct": {
            reason: round(100 * count / samples, 1)
            for reason, count in sorted(stalls.items(), key=lambda x: -x[1])
            if count
        },
    }


def read_ncu(bundle_dir: Path) -> dict:
    """ncu summaries per kernel short name, from the raw-page CSVs of ncu_top_kernels.sh.

    The raw CSVs and .ncu-rep files stay next to the bundle; only the summary goes in.
    """
    results = {}
    for path in sorted((bundle_dir / "ncu").glob("*.raw.csv")):
        with path.open() as f:
            rows = list(csv.reader(f))
        if len(rows) < 3:  # header, units, at least one launch
            continue
        header, units, data = rows[0], rows[1], rows[2:]
        summary = summarize_ncu(header, units, data)
        summary["kernel"] = data[0][header.index("Kernel Name")][:300]
        results[path.name.removesuffix(".raw.csv")] = summary
    return results


def soc_columns(soc, launch_ns, columns, frames, meta, slices, others) -> dict:
    """Per-launch DRAM means into `columns`, and 1 ms means per frame for the timeline."""
    starts = np.array([a for a, _ in launch_ns], dtype=np.int64)
    ends = np.array([b for _, b in launch_ns], dtype=np.int64)
    for key, (ts, values) in soc.items():
        columns[f"soc_{key}"], counts = window_means(ts, values, starts, ends)
    columns["soc_n"] = counts
    # Time-slicing: inside tenant 0's own slices only its context holds the GPU, so the
    # GPU's DRAM traffic there is tenant 0's. Under MPS the clients run at the same time.
    own = None
    if slices is not None and not (meta.get("sharing") or "").startswith("mps"):
        own = [(a, b) for a, b, pid in slices if pid not in others]
        for key in ("gpu_read", "gpu_write"):
            ts, values = soc[key]
            columns[f"soc_{key}_own"], counts = window_means(
                ts, values, starts, ends, inside(ts, own)
            )
        columns["soc_own_n"] = counts
    any_ts = next(iter(soc.values()))[0]
    bins = {key: {} for key in soc}
    coverage = {}  # share of each frame's 1 ms bins with at least one sample
    for index, frame in enumerate(frames):
        t0, t_end = frame[0][0], max(k[1] for k in frame)
        edges = np.arange(t0, t_end + 1_000_000, 1_000_000)
        for key, (ts, values) in soc.items():
            bins[key][str(index)], counts = window_means(ts, values, edges[:-1], edges[1:])
        coverage[str(index)] = round(sum(c > 0 for c in counts) / max(1, len(counts)), 3)
    return {
        "source": SOC_SOURCE,
        "unit": "% of peak sustained DRAM throughput",
        "scope": "device: the SoC memory controller; gpu_* is every process's GPU traffic, "
        "dram_* all traffic (CPU, GPU and other engines)",
        "sample_interval_us": round(float(np.median(np.diff(any_ts))) / 1e3, 2)
        if len(any_ts) > 1
        else None,
        "own_slices": own is not None,
        # nsys can start SoC sampling seconds after the trace: frames before it have none
        "first_sample_ns": int(any_ts[0]) if len(any_ts) else None,
        "coverage": coverage,
        "bin_ms": 1,
        "bins": bins,
    }


USUAL_CLOCK_MHZ = 1386.0  # the GPU clock of every kept capture so far (120W mode, not pinned)


LIMIT_KEYS = ("governor", "min_freq", "max_freq")


def frame_clock(clock_csv: Path, client: list[dict]) -> list[float] | None:
    """GPU clock samples (MHz) taken while a traced frame was in flight, or None when the
    capture has no gpu_clock.csv or its frames have no monotonic times (older captures)."""
    spans = [
        (f["t_send_monotonic_s"], f["t_done_monotonic_s"])
        for f in client
        if f.get("t_send_monotonic_s") is not None and f.get("t_done_monotonic_s") is not None
    ]
    if not clock_csv.exists() or not spans:
        return None
    out = []
    for line in clock_csv.read_text().splitlines()[1:]:
        t, mhz = line.split(",")
        if mhz and any(a <= float(t) <= b for a, b in spans):
            out.append(float(mhz))
    return out


def clock_warnings(meta: dict, during_frames: list[float] | None = None) -> list[str]:
    """The GPU clock dropped while frames ran, or someone changed or capped the limits.

    With samples from the frames, only those count: the governor drops the clock as soon
    as the GPU goes idle, so the reading after the trace can be low on a good capture."""
    out = []
    if during_frames is not None:
        if not during_frames:
            out.append("no GPU clock samples fall inside the traced frames")
        elif min(during_frames) < USUAL_CLOCK_MHZ:
            out.append(
                f"the GPU clock fell to {min(during_frames):g} MHz while frames ran "
                f"(usual {USUAL_CLOCK_MHZ:g}; {len(during_frames)} samples)"
            )
    else:
        before, after = meta.get("gpu_clock_mhz_before"), meta.get("gpu_clock_mhz_after")
        if before is not None and after is not None and before != after:
            out.append(f"the GPU clock changed during the capture: {before:g} -> {after:g} MHz")
    limits = [meta.get("gpu_clock_limits_before"), meta.get("gpu_clock_limits_after")]
    limits = [{k: x.get(k) for k in LIMIT_KEYS} for x in limits if x]
    if len(limits) == 2 and limits[0] != limits[1]:
        out.append(f"the GPU clock limits changed during the capture: {limits[0]} -> {limits[1]}")
    capped = [
        x["max_freq"] for x in limits if x.get("max_freq") and x["max_freq"] < USUAL_CLOCK_MHZ
    ]
    if capped:
        out.append(
            f"the GPU clock was capped at {min(capped):g} MHz (usual {USUAL_CLOCK_MHZ:g}): "
            "someone set the clock limits; times are not comparable with other captures"
        )
    return out


def read_cuda_memory(db: sqlite3.Connection, frames: list[dict], ends: list[int]) -> dict | None:
    """CUDA allocations and frees from nsys --cuda-memory-usage (#19 Tier 1): bytes held over
    time per frame, device memory and pinned host memory apart.

    Under `nsys launch` the events start with the process (2026-12-19: the first one 7 s before
    the trace session), so the levels are absolute: device memory held matched nvidia-smi's
    per-process figure within 2% (7,023 against 7,162 MiB; the rest is the CUDA context and
    code, which no allocation call makes). `covers_start` says whether the trace saw that."""
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    if "CUDA_GPU_MEMORY_USAGE_EVENTS" not in tables:
        return None
    ops = {}
    if "ENUM_CUDA_DEV_MEM_EVENT_OPER" in tables:
        ops = dict(db.execute("select id, name from ENUM_CUDA_DEV_MEM_EVENT_OPER"))
    kinds = {}
    if "ENUM_CUDA_MEM_KIND" in tables:
        kinds = dict(db.execute("select id, label from ENUM_CUDA_MEM_KIND"))
    events = db.execute(
        "select start, bytes, memoryOperationType, memKind from CUDA_GPU_MEMORY_USAGE_EVENTS "
        "order by start"
    ).fetchall()
    held = {"device": 0, "pinned host": 0, "other": 0}
    series = []
    for start, size, op, kind in events:
        label = str(kinds.get(kind, kind)).lower()
        group = "pinned host" if "pinned" in label else "device" if "device" in label else "other"
        name = str(ops.get(op, op)).upper()
        held[group] += -size if "DEALLOC" in name or "FREE" in name else size
        series.append((start, held["device"], held["pinned host"]))
    per_frame = {}
    for f, end in zip(frames, ends, strict=True):
        before = [x for x in series if x[0] < f["t0_ns"]]
        first = [[0.0, before[-1][1], before[-1][2]]] if before else [[0.0, 0, 0]]
        inside = [[round((t - f["t0_ns"]) / 1e3, 2), d, h] for t, d, h in series
                  if f["t0_ns"] <= t <= end]  # fmt: skip
        per_frame[str(f["index"])] = first + inside
    covers_start = bool(series) and series[0][0] < 0  # before the trace session started
    return {
        "source": "nsys --cuda-memory-usage (CUDA_GPU_MEMORY_USAGE_EVENTS)",
        "scope": "tenant 0's CUDA allocations, "
        + ("from process start (absolute levels)" if covers_start
           else "from the trace's first event (a change, not a level)"),
        "covers_start": covers_start, "events": len(events),
        "held_bytes_end": held, "first_event_ns": series[0][0] if series else None,
        "columns": ["t_us", "device_bytes", "pinned_host_bytes"], "frames": per_frame,
    }  # fmt: skip


def read_os_scheduler(db: sqlite3.Connection, frames: list[dict], ends: list[int]) -> dict | None:
    """OS thread scheduling of the traced process (nsys --cpuctxsw, #17 scheduler records):
    per frame, each thread's on-CPU intervals. Kept apart from GPU context switches."""
    tables = {r[0] for r in db.execute("select name from sqlite_master where type = 'table'")}
    if "SCHED_EVENTS" not in tables:
        return None
    rows = db.execute(
        "select start, cpu, isSchedIn, globalTid from SCHED_EVENTS order by start"
    ).fetchall()
    if not rows:
        return None
    running: dict[int, tuple[int, int]] = {}
    intervals = []  # (start, end, tid, cpu)
    for start, cpu, sched_in, gtid in rows:
        if sched_in:
            running[gtid] = (start, cpu)
        elif gtid in running:
            a, c = running.pop(gtid)
            intervals.append((a, start, gtid & 0xFFFFFF, c))
    intervals.sort()  # by start (they close in switch-out order)
    tids = sorted({tid for _, _, tid, _ in intervals})
    index = {tid: i for i, tid in enumerate(tids)}
    per_frame = {}
    for f, end in zip(frames, ends, strict=True):
        per_frame[str(f["index"])] = [
            [round((max(a, f["t0_ns"]) - f["t0_ns"]) / 1e3, 1),
             round((min(b, end) - max(a, f["t0_ns"])) / 1e3, 1), index[tid], c]
            for a, b, tid, c in intervals if b > f["t0_ns"] and a < end
        ]  # fmt: skip
    return {
        "source": "nsys --cpuctxsw=process-tree (SCHED_EVENTS): OS thread switches, not GPU",
        "threads": tids, "switches": len(rows), "columns": ["t_us", "dur_us", "thread", "cpu"],
        "frames": per_frame,
    }  # fmt: skip


CLOCK_ALIGNMENT = (
    "gpu_clock.csv (capture, CLOCK_MONOTONIC, every 20 ms) aligned to the trace by nsys's "
    "session start in the target system clock (TARGET_INFO_SESSION_START_TIME.systemClockNs); "
    "the value at a launch is the last sample at or before its start"
)


def kernel_clocks(db: sqlite3.Connection, clock_csv: Path, launch_ns: list) -> tuple | None:
    """GPU clock (MHz) at each launch's start, and the trace-time samples; None if unknown.

    2026-12-19: with idle neighbours the governor held 315 MHz for the first ~150 ms of each
    frame, which doubled the language model's first mul_mat_vec_q launches. The per-launch
    clock shows such a cause next to the kernel."""
    if not clock_csv.exists():
        return None
    try:
        (base_ns,) = db.execute(
            "select systemClockNs from TARGET_INFO_SESSION_START_TIME"
        ).fetchone()
    except (sqlite3.Error, TypeError):
        return None
    rows = [line.split(",") for line in clock_csv.read_text().splitlines()[1:]]
    samples = [(float(t), float(m)) for t, m in rows if m]
    if not samples or not launch_ns:
        return None
    ts = np.array([t for t, _ in samples])
    mhz = [m for _, m in samples]
    starts = base_ns / 1e9 + np.array([a for a, _ in launch_ns], dtype=np.float64) / 1e9
    at = np.searchsorted(ts, starts, side="right") - 1
    per_launch = [mhz[i] if i >= 0 and starts[j] - ts[i] <= 0.1 else None for j, i in enumerate(at)]
    trace_ns = [int((t - base_ns / 1e9) * 1e9) for t in ts]  # sample times in trace time
    return per_launch, list(zip(trace_ns, mhz, strict=True))


def assemble(bundle_dir: Path, db: sqlite3.Connection) -> dict:
    gpu = read_gpu(db)
    kernels = read_kernels(db)
    memcpy = read_memcpy(db)
    client = [json.loads(line) for line in (bundle_dir / "frames.jsonl").read_text().splitlines()]
    meta = json.loads((bundle_dir / "meta.json").read_text())
    streams = label_streams(kernels, (meta.get("serving") or {}).get("engine", "llama"))
    slices = read_gpu_slices(db)
    owners = slice_owners(db, slices) if slices is not None else []
    owner_index = {o["pid"]: i for i, o in enumerate(owners)}
    others = {o["pid"] for o in owners if not o["tenant0"]}

    names: dict[str, int] = {}
    name_rows = []
    launch_ns: list[tuple[int, int]] = []  # absolute (start, end) of each kernel row
    frames_out = []
    columns: dict[str, list] = defaultdict(list)
    # Frames: an NVTX marker from the measured process, else the client's send-to-finish
    # times on the trace clock, else (older captures) gaps between kernels taken in order.
    by_order = split_frames(kernels)
    order_source = (
        f"gaps of more than {FRAME_GAP_NS / 1e6:g} ms between kernels, in order (inferred)"
    )
    frames, frame_match = by_order, {"method": "order", "source": order_source}
    time_source = (
        "client send-to-finish times (CLOCK_MONOTONIC) on the trace clock via nsys's session start"
    )
    for method, windows, source in (
        ("marker", marker_windows(db), f"NVTX ranges '{MARKER}<i>' from the measured process"),
        ("time", time_windows(db, client), time_source),
    ):
        if windows:
            frames, outside = match_frames(kernels, windows)
            same = [len(f) for f in frames] == [len(f) for f in by_order]
            frame_match = {"method": method, "source": source, "kernels_outside": outside,
                           "agrees_with_order": same}  # fmt: skip
            break
    for index, frame in enumerate(frames):
        t0, t_end = frame[0][0], max(k[1] for k in frame)
        by_family: dict[str, float] = defaultdict(float)
        by_stream: dict[str, float] = defaultdict(float)
        for start, end, short, full, stream, graph, blocks, threads, regs, smem, corr in frame:
            if short not in names:
                names[short] = len(name_rows)
                name_rows.append({"short": short, "full": full[:300], "family": family(short)})
            bps = blocks_per_sm(gpu, threads, regs, smem)
            columns["frame"].append(index)
            columns["start_us"].append(round((start - t0) / 1e3, 2))
            columns["dur_us"].append(round((end - start) / 1e3, 2))
            columns["name"].append(names[short])
            columns["stream"].append(stream)
            columns["graph"].append(graph)
            columns["blocks"].append(blocks)
            columns["threads"].append(threads)
            columns["regs"].append(regs)
            columns["smem"].append(smem)
            columns["blocks_per_sm"].append(bps)
            columns["corr"].append(corr)
            launch_ns.append((start, end))
            by_family[family(short)] += (end - start) / 1e6
            by_stream[streams[stream]] += (end - start) / 1e6
        side = client[index] if index < len(client) else {}
        idle = idle_ns(frame)
        inside = [(a, b, pid) for a, b, pid in (slices or []) if overlap_ns(a, b, t0, t_end)]
        others_on_gpu = union_ns(
            [(max(a, t0), min(b, t_end)) for a, b, pid in inside if pid in others]
        )
        frames_out.append(
            {
                "index": index,
                "client_latency_ms": side.get("latency_ms"),
                "engine_prompt_ms": side.get("prompt_ms"),
                "gpu_span_ms": round((t_end - t0) / 1e6, 2),
                "kernel_ms": round(sum(k[1] - k[0] for k in frame) / 1e6, 2),
                "idle_ms": round(idle / 1e6, 2),
                "busy_ms": round((t_end - t0 - idle) / 1e6, 2),
                "gpu_slices_tenant0": None
                if slices is None
                else sum(pid not in others for _, _, pid in inside),
                "others_on_gpu_ms": None if slices is None else round(others_on_gpu / 1e6, 2),
                "kernels": len(frame),
                "by_family_ms": {k: round(v, 2) for k, v in sorted(by_family.items())},
                "by_stream_ms": {k: round(v, 2) for k, v in sorted(by_stream.items())},
                "t0_ns": t0,
            }
        )

    frame_t0 = [f["t0_ns"] for f in frames_out]
    slice_rows = []
    for f, frame in zip(frames_out, frames, strict=True):
        t_end = max(k[1] for k in frame)
        for a, b, pid in slices or []:
            if overlap_ns(a, b, f["t0_ns"], t_end):
                slice_rows.append([f["index"], round((a - f["t0_ns"]) / 1e3, 2),
                                   round((b - a) / 1e3, 2), owner_index[pid]])  # fmt: skip
    memcpy_rows = []
    for start, end, size, kind, stream in memcpy:
        index = max((i for i, t in enumerate(frame_t0) if t <= start), default=None)
        if index is not None:
            memcpy_rows.append([index, round((start - frame_t0[index]) / 1e3, 2),
                                round((end - start) / 1e3, 2), size, kind, stream])  # fmt: skip

    ends = [max(k[1] for k in f) for f in frames]
    cuda_memory = read_cuda_memory(db, frames_out, ends)
    os_scheduler = read_os_scheduler(db, frames_out, ends)
    telemetry = telemetry_module.for_bundle(
        bundle_dir, meta, frames_out, ends, session_start_ns(db)
    )
    clocks = kernel_clocks(db, bundle_dir / "gpu_clock.csv", launch_ns)
    gpu_clock = None
    if clocks is not None:
        columns["gpu_clock_mhz"] = clocks[0]
        per_frame = {}
        for f, frame in zip(frames_out, frames, strict=True):
            t_end = max(k[1] for k in frame)
            per_frame[str(f["index"])] = [
                [round((t - f["t0_ns"]) / 1e3, 1), m] for t, m in clocks[1]
                if f["t0_ns"] - 20e6 <= t <= t_end
            ]  # fmt: skip
        gpu_clock = {"source": CLOCK_ALIGNMENT, "frames": per_frame}

    warnings = []
    during = frame_clock(bundle_dir / "gpu_clock.csv", client)
    warnings += clock_warnings(meta, during)
    if meta.get("valid_for_timing") is False:
        warnings.append(
            "captured on a busy GPU (--allow-busy-gpu, preflight "
            f"{meta['preflight'].get('verdict')}): a check that it runs; times and DRAM are "
            "not measurements"
        )
    if meta.get("os_scheduler") and os_scheduler is None:
        texts = [t for (t,) in db.execute("select text from DIAGNOSTIC_EVENT")]
        reason = next((t for t in texts if "context switch" in (t or "")), "no SCHED_EVENTS")
        warnings.append(
            "OS scheduler records were requested but not collected: "
            f"{reason.splitlines()[0][:160]} (perf_event_paranoid > 1 needs root)"
        )
    if frame_match["method"] != "order" and not frame_match["agrees_with_order"]:
        warnings.append(
            f"frames matched by {frame_match['method']} differ from the order-based split "
            f"({frame_match['kernels_outside']} kernels outside every frame): check the trace"
        )
    if len(frames_out) != len(client):
        warnings.append(f"{len(frames_out)} frames in the trace, {len(client)} sent by the client")
    assigned = sms_assigned(meta, gpu)
    if assigned["agrees"] is False:
        warnings.append(
            f"MPS says the partition has {assigned['sms']} SMs, but the tenant's CUDA context "
            f"saw {gpu['sms']} (nsys): the partition may not hold"
        )
    if not frames_out:
        warnings.append("no kernels in the trace: nothing to chart")
    soc_dram = None
    soc = read_soc_dram(db)
    if soc:
        soc_dram = soc_columns(soc, launch_ns, columns, frames, meta, slices, others)
    if slices is not None:
        # The preflight only looks before the capture: a labmate's job that starts later
        # shows up here, as a process other than tenant 0 and its neighbours on the GPU.
        neighbours = max(0, (meta.get("tenants") or 1) - 1)
        counts = defaultdict(int)
        for _, _, pid in slices:
            counts[pid] += 1
        strangers = [o for o in owners if not o["tenant0"]]
        if len(strangers) > neighbours:
            listed = ", ".join(
                f"{o['name']} pid {o['pid']} ({counts[o['pid']]} slices)" for o in strangers
            )
            warnings.append(
                f"{len(strangers)} other processes held the GPU during the capture; the cell has "
                f"{neighbours} neighbour(s): another job shared the GPU ({listed})"
            )
    if soc_dram:
        short = [i for i, share in soc_dram["coverage"].items() if share < 1]
        if short:
            warnings.append(
                f"SoC DRAM samples do not cover frame(s) {', '.join(short)} "
                f"(coverage {', '.join(str(soc_dram['coverage'][i]) for i in short)})"
            )
    deadline = None
    if meta.get("deadline_s"):
        deadline = {"ms": meta["deadline_s"] * 1e3, "origin": meta.get("deadline_origin")}
    bundle = {
        "format": FORMAT,
        "meta": meta,
        "gpu": gpu,
        "sms_assigned": assigned,
        "streams": {str(s): label for s, label in streams.items()},
        "names": name_rows,
        "frames": frames_out,
        "kernels": columns,
        "gpu_clock": gpu_clock,
        "frame_match": frame_match,
        "cuda_memory": cuda_memory,
        "os_scheduler": os_scheduler,
        "telemetry": telemetry,
        "memcpy": memcpy_rows,
        "gpu_slices": None if slices is None else {"owners": owners, "rows": slice_rows},
        "deadline": deadline,
        "gpu_metrics": read_gpu_metrics(db),
        "soc_dram": soc_dram,
        "ncu": read_ncu(bundle_dir),
        "ncu_repeats": ncu_module.read_repeats(bundle_dir),
        # #19 block map: the allocator's plans from a separate run (visualizer.memory_plan)
        "memory_plan": json.loads((bundle_dir / "memory_plan.json").read_text())
        if (bundle_dir / "memory_plan.json").exists()
        else None,
        "warnings": warnings,
    }
    return bundle


def build(bundle_dir: Path) -> dict:
    """Write bundle.json for one capture, replacing the file whole: the server may be reading it."""
    if not (bundle_dir / "profile.sqlite").exists():
        # sqlite3.connect would create an empty file and fail later on a missing table
        raise FileNotFoundError(
            f"{bundle_dir / 'profile.sqlite'} not found: rebuild where the raw files are "
            "(RAW.txt in the folder says where)"
        )
    with closing(sqlite3.connect(bundle_dir / "profile.sqlite")) as db:
        bundle = assemble(bundle_dir, db)
    partial = bundle_dir / "bundle.json.partial"
    partial.write_text(json.dumps(bundle, separators=(",", ":")))
    partial.replace(bundle_dir / "bundle.json")
    return bundle


def frame_line(frame: dict) -> str:
    """One line for the command-line summary. The client's latency is missing for some frames."""
    latency = frame["client_latency_ms"]
    client = "client latency unknown" if latency is None else f"client {latency:.0f} ms"
    return (
        f"frame {frame['index']}: {frame['kernels']} kernels, "
        f"GPU span {frame['gpu_span_ms']} ms, idle {frame['idle_ms']} ms, {client}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle_dir", type=Path)
    args = parser.parse_args()
    bundle = build(args.bundle_dir)
    for frame in bundle["frames"]:
        print(frame_line(frame))
    for warning in bundle["warnings"]:
        print("warning:", warning)


if __name__ == "__main__":
    main()
