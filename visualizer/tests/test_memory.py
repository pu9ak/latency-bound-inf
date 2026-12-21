import sqlite3

from visualizer.memory import dram_by_family, pin_gap, switch_back
from visualizer.tests.test_compare import make_bundle


def test_the_pin_gap_runs_from_the_last_kernel_before_to_the_first_after():
    db = sqlite3.connect(":memory:")
    db.execute("create table CUPTI_ACTIVITY_KIND_KERNEL (start, end)")
    ms = 1_000_000
    db.executemany("insert into CUPTI_ACTIVITY_KIND_KERNEL values (?, ?)",
                   [(0, 10 * ms), (20 * ms, 30 * ms)])  # fmt: skip
    gap = pin_gap(db, 12 * ms, 15 * ms)  # pinned 12-15 ms: the GPU is idle 10-20 ms
    assert gap == {"kernels_during": 0, "busy_ms": 0.0, "gap_ms": 10.0}
    busy = pin_gap(db, 25 * ms, 35 * ms)  # a kernel runs 25-30 ms of the pin
    assert busy["kernels_during"] == 1 and busy["busy_ms"] == 5.0


def slices_bundle(launches, own_rows):
    bundle = make_bundle(launches, [10] * 3, sharing="timeslice")
    bundle["gpu_slices"] = {
        "owners": [{"pid": 1, "name": "t0", "tenant0": True}],
        "rows": [[f, a, d, 0] for f, a, d in own_rows],
    }
    return bundle


def test_switch_back_compares_launches_early_and_late_in_a_slice():
    # one slice per frame, 0-2000 us; 'k' starts at 10 us (early) and 500 us (late)
    launches, own = [], []
    for f in range(3):
        own.append((f, 0, 2000))
        launches += [(f, 10, 30, "k", 1, 32), (f, 500, 20, "k", 1, 32)]
        launches.append((f, 1900, 500, "k", 1, 32))  # outlives the slice: left out
    rows = switch_back(slices_bundle(launches, own), early_us=100, minimum=1)
    [row] = rows
    assert (row["early_n"], row["late_n"]) == (2, 2)  # frame 0 is not used
    assert (row["early_us"], row["late_us"]) == (30, 20) and row["ratio"] == 1.5
    assert row["extra_ms"] == 0.02  # 10 us x 2 early launches
    assert switch_back(make_bundle(launches, [10] * 3, sharing="mps-partitioned")) == []


def test_dram_by_family_weights_each_launch_by_its_samples():
    launches = [(f, 0, 10, "flash_attn", 4, 256) for f in range(3)]
    launches += [(f, 20, 10, "mul_mat", 1, 32) for f in range(3)]
    bundle = make_bundle(launches, [1, 2, 3])
    k = bundle["kernels"]
    # rows: 3 attention launches (frames 0-2), then 3 matmul launches
    k["soc_gpu_read"] = [99.0, 10.0, 20.0, 99.0, 5.0, None]
    k["soc_gpu_write"] = [99.0, 1.0, 2.0, 99.0, 1.0, None]
    k["soc_n"] = [9, 1, 3, 9, 4, 0]
    bundle["soc_dram"] = {"own_slices": False}
    rows = {r["family"]: r for r in dram_by_family(bundle)}
    assert (
        rows["attention"]["read_pct"] == (10 * 1 + 20 * 3) / 4 and rows["attention"]["samples"] == 4
    )
    assert rows["matmul"]["read_pct"] == 5.0 and rows["matmul"]["scope"].startswith("device-wide")
