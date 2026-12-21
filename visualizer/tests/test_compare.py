import json
from pathlib import Path

from visualizer.compare import compare, groups, memory, summarize, union_us

FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "results/2026-11-30-preflight-and-partition-checks/profile-s4-n1-6sm/bundle.json"
)


def make_bundle(launches, latencies, *, sharing="timeslice", sms=20, trace="software",
                deadline_ms=4500.0, ncu=None, gpu_metrics=None, ctx=True):  # fmt: skip
    """A small bundle. launches: (frame, start_us, dur_us, name, blocks, threads)."""
    names = sorted({launch[3] for launch in launches})
    kernels = {k: [] for k in ("frame", "start_us", "dur_us", "name", "blocks", "threads", "corr")}
    for i, (frame, start, dur, name, blocks, threads) in enumerate(launches):
        for key, value in zip(
            kernels, (frame, start, dur, names.index(name), blocks, threads, 1000 + i), strict=True
        ):
            kernels[key].append(value)
    frames = []
    for index, latency in enumerate(latencies):
        rows = [launch for launch in launches if launch[0] == index]
        span = max(s + d for _, s, d, *_ in rows) / 1e3 if rows else 0.0
        busy = union_us([(s, s + d) for _, s, d, *_ in rows]) / 1e3
        frames.append(
            {"index": index, "client_latency_ms": latency, "gpu_span_ms": span, "busy_ms": busy,
             "idle_ms": span - busy, "kernels": len(rows), "t0_ns": index * 10**10,
             "gpu_slices_tenant0": 0 if ctx else None, "others_on_gpu_ms": 0.0 if ctx else None}
        )  # fmt: skip
    return {
        "meta": {"name": sharing, "sharing": sharing, "cuda_trace": trace, "period_s": 10.0},
        "gpu": {"name": "Thor", "sms": sms},
        "sms_assigned": {"sms": sms, "of": 20, "source": "test", "agrees": True},
        "names": [
            {"short": n, "full": n, "family": "attention" if "attn" in n else "matmul"}
            for n in names
        ],  # fmt: skip
        "frames": frames,
        "kernels": kernels,
        "memcpy": [],
        "gpu_slices": {"owners": [], "rows": []} if ctx else None,
        "deadline": {"ms": deadline_ms, "origin": "request send"} if deadline_ms else None,
        "ncu": ncu or {},
        "gpu_metrics": gpu_metrics,
        "warnings": [],
    }


def test_union_counts_overlapping_kernels_once():
    # T4: target-kernel intervals [0,10], [5,12], [20,30] ms: span 30, busy 22, gaps 8.
    assert union_us([(0, 10), (5, 12), (20, 30)]) == 22
    assert union_us([(20, 30), (0, 10), (5, 12)]) == 22  # order does not matter
    assert union_us([]) == 0


def test_a_group_is_one_kernel_name_at_one_launch_shape():
    launches = [(f, 0, 1000, "mul_mat", 64, 128) for f in range(3)]
    launches += [(f, 2000, 500, "mul_mat", 8, 128) for f in range(3)]
    by_group, families = groups(make_bundle(launches, [1, 2, 3]))
    assert set(by_group) == {"mul_mat|64|128", "mul_mat|8|128"}
    assert by_group["mul_mat|64|128"]["ms_per_frame"] == 1.0
    assert by_group["mul_mat|8|128"]["ms_per_frame"] == 0.5
    assert families == {"matmul": 1.5}
    # the first traced frame is left out; the evidence row names a used frame and its correlation
    assert by_group["mul_mat|64|128"]["example"] == {"frame": 1, "corr": 1001}


def test_misses_count_late_and_unanswered_frames_against_the_used_frames():
    launches = [(f, 0, 1000, "k", 1, 32) for f in range(5)]
    bundle = make_bundle(launches, [9000, 4000, 4600, None, 4400], deadline_ms=4500)
    s = summarize(bundle)
    assert s["frames_used"] == [1, 2, 3, 4]  # frame 0 is left out
    assert s["misses"] == 2  # 4600 ms is late, frame 3 never answered
    assert summarize(bundle, deadline_ms=5000)["misses"] == 1  # only the unanswered frame
    assert summarize(make_bundle(launches, [1] * 5, deadline_ms=None))["misses"] is None


def test_swapping_the_captures_reverses_every_delta():
    fast = make_bundle([(f, 0, 1000, "flash_attn", 4, 256) for f in range(3)], [4400] * 3,
                       sharing="mps-partitioned", sms=6)  # fmt: skip
    slow_launches = [(f, 0, 1500, "flash_attn", 4, 256) for f in range(3)]
    slow_launches += [(f, 3000, 200, "mul_mat", 1, 32) for f in range(3)]
    slow = make_bundle(slow_launches, [4600] * 3)
    ab, ba = compare(fast, slow), compare(slow, fast)
    for x, y in zip(ab["frame"], ba["frame"], strict=True):
        assert x["delta"] == (None if y["delta"] is None else -y["delta"])
    assert {r["key"]: r["delta_ms"] for r in ab["kernels"]} == {
        "flash_attn|4|256": 0.5, "mul_mat|1|32": None,  # only in B: unknown, not a difference
    }  # fmt: skip
    assert {r["key"]: r["delta_ms"] for r in ba["kernels"]}["flash_attn|4|256"] == -0.5
    assert ab["a"]["misses"] == 0 and ab["b"]["misses"] == 2
    assert {s["setting"]: s["differs"] for s in ab["settings"]}["assigned SMs"] is True


def test_different_traces_and_missing_context_switches_are_called_out():
    one = make_bundle([(0, 0, 10, "k", 1, 32)], [1], trace="software")
    other = make_bundle([(0, 0, 10, "k", 1, 32)], [1], trace="hardware", ctx=False)
    warnings = compare(one, other)["warnings"]
    assert any("different CUDA traces" in w for w in warnings)
    assert any("B: GPU context switches were not recorded" in w for w in warnings)
    mps = make_bundle([(0, 0, 10, "k", 1, 32)], [1], sharing="mps-partitioned")
    assert any("A: under MPS" in w for w in compare(mps, one)["warnings"])


def test_memory_is_unknown_with_a_reason_never_zero():
    bundle = make_bundle([(0, 0, 10, "flash_attn", 4, 256)], [1])
    [group] = groups(bundle)[0].values()
    result = memory(bundle, group)
    assert result["l2_hit"]["value"] is None and "Nsight Compute" in result["l2_hit"]["why"]
    assert result["dram"][0]["value"] is None and "root" in result["dram"][0]["why"]


def test_l2_comes_from_a_separate_ncu_run_and_dram_from_device_samples_inside_the_launches():
    ncu = {"flash_attn": {"l2_hit_pct": 97.095, "launches": 2}}
    t1 = 1 * 10**10  # frame 1 starts here; its launch runs 0 to 1000 us
    metrics = {
        "DRAM Read Bandwidth [Throughput %]": [(t1 + 100_000, 40.0), (t1 + 900_000, 60.0),
                                               (t1 + 5_000_000, 99.0)],  # last one is outside
        "SM Active [Throughput %]": [(t1 + 100_000, 80.0)],
    }  # fmt: skip
    launches = [(f, 0, 1000, "flash_attn", 4, 256) for f in range(2)]
    bundle = make_bundle(launches, [1, 2], ncu=ncu, gpu_metrics=metrics)
    [group] = groups(bundle)[0].values()
    result = memory(bundle, group)
    assert result["l2_hit"]["value"] == 97.095
    assert "separate run" in result["l2_hit"]["scope"]
    [dram] = result["dram"]
    assert dram["metric"] == "DRAM Read Bandwidth [Throughput %]"
    assert dram["value"] == 50.0 and dram["samples"] == 2
    assert dram["scope"].startswith("device-wide")


def test_the_saved_capture_compared_with_itself_has_no_differences():
    bundle = json.loads(FIXTURE.read_text())  # format 1: no busy_ms, ctx switches or deadline
    result = compare(bundle, bundle)
    assert all(r["delta"] in (0, None) for r in result["frame"])
    assert all(r["delta_ms"] == 0 for r in result["kernels"])
    assert result["a"]["sms"]["sms"] == 6
    assert result["a"]["misses"] is None  # this capture had no deadline
    assert any("context switches were not recorded" in w for w in result["warnings"])


def test_soc_dram_for_a_group_is_the_mean_of_every_sample_inside_its_launches():
    from visualizer.compare import soc_memory

    launches = [(f, 0, 1000, "flash_attn", 4, 256) for f in range(3)]
    bundle = make_bundle(launches, [1, 2, 3])
    k = bundle["kernels"]
    # frame 0 is left out; frame 1 has 10 samples at 10%, frame 2 has 30 at 30%
    k["soc_gpu_read"], k["soc_n"] = [99.0, 10.0, 30.0], [5, 10, 30]
    k["soc_gpu_read_own"], k["soc_own_n"] = [None, None, 40.0], [0, 0, 4]
    bundle["soc_dram"] = {"unit": "% of peak", "source": "t264", "own_slices": True}
    [group] = groups(bundle)[0].values()
    rows = {r["metric"]: r for r in soc_memory(bundle, group)}
    assert rows["GPU DRAM read"]["value"] == 25.0 and rows["GPU DRAM read"]["samples"] == 40
    assert rows["GPU DRAM read"]["scope"].startswith("device-wide")
    assert rows["GPU DRAM read"]["frames"] == [1, 2] and rows["GPU DRAM read"]["frames_used"] == [
        1,
        2,
    ]
    own = rows["GPU DRAM read, tenant 0's own time slices"]
    assert own["value"] == 40.0 and own["samples"] == 4


def test_under_time_slicing_kernel_time_splits_into_time_holding_the_gpu():
    from visualizer.compare import intersect_us

    # tenant 0 holds the GPU 0-2 and 6-8 ms; its kernel stays open 1-7 ms
    assert intersect_us([(1000, 7000)], [(0, 2000), (6000, 8000)]) == 2000
    assert intersect_us([(0, 10)], []) == 0

    launches = [(f, 1000, 6000, "flash_attn", 4, 256) for f in range(2)]
    sliced = make_bundle(launches, [10, 10], sharing="timeslice")
    sliced["gpu_slices"] = {
        "owners": [
            {"pid": 1, "name": "t0", "tenant0": True},
            {"pid": 2, "name": "n", "tenant0": False},
        ],
        "rows": [
            [f, a, 2000, o] for f in range(2) for a, o in ((0, 0), (2000, 1), (4000, 1), (6000, 0))
        ],
    }
    [group] = groups(sliced)[0].values()
    assert group["ms_per_frame"] == 6.0 and group["on_gpu_ms_per_frame"] == 2.0
    # inside the 0-7 ms span: 0-2 ms and 6-7 ms
    assert summarize(sliced)["values"]["tenant0_on_gpu_ms"] == 3.0
    mps = make_bundle(launches, [10, 10], sharing="mps-partitioned")
    assert groups(mps)[0]["flash_attn|4|256"]["on_gpu_ms_per_frame"] is None
