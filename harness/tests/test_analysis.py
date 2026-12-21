"""harness.analysis: one arithmetic for every reader of a cell, and the fast paths checked
against the plain scans they replaced."""

import json
import math
import random
import time

import pytest

from harness import analysis, compare, partition, results
from harness.analysis import (
    GAP_GUARD_S,
    DeviceTrace,
    gap_intervals,
    load_between_requests,
    load_in_intervals,
    miss_rows,
    stop_reason,
)
from harness.collect import collect
from harness.device import DeviceSample
from harness.records import RequestRecord, read_records, write_records
from harness.report import report
from harness.tables import markdown_table
from harness.tests.test_report import INTERRUPT, make_record, write_cell


def brute_clock_at(samples, clock, t):
    """The last reading of `clock` at or before t, by scanning every sample."""
    found = math.nan
    for s in sorted(samples, key=lambda s: s.t):
        value = getattr(s, f"{clock}_mhz")
        if s.t <= t and value is not None:
            found = value
    return found


def test_clock_at_matches_a_scan_of_every_sample():
    rng = random.Random(0)
    samples = []
    for i in range(3000):
        # Memory clock read on every 7th sample only, as memory_clock_interval_s does.
        memory = 3200.0 + rng.random() if i % 7 == 0 else None
        gpu = 315.0 + rng.random() * 1000 if rng.random() < 0.9 else None
        samples.append(
            DeviceSample(t=i * 0.01, gpu_w=1.0, board_w=1.0, gpu_mhz=gpu, memory_mhz=memory)
        )
    trace = DeviceTrace(samples)
    for _ in range(500):
        t = rng.uniform(-1.0, 35.0)  # before the first reading, inside, and after the last
        for clock in ("gpu", "memory"):
            got, want = trace.clock_at(clock, t), brute_clock_at(samples, clock, t)
            assert (math.isnan(got) and math.isnan(want)) or got == want, (clock, t)


def test_interval_load_matches_a_scan_with_overlapping_gaps():
    rng = random.Random(1)
    intervals = []
    for _ in range(200):
        start = rng.uniform(0, 100)
        intervals.append((start, start + rng.uniform(-1.0, 4.0)))  # some empty, some overlapping
    samples = [(rng.uniform(-5, 105), rng.uniform(0, 100)) for _ in range(4000)]
    want = [load for t, load in samples if any(start <= t < end for start, end in intervals)]
    got = load_in_intervals(samples, intervals)
    assert sorted(got.tolist()) == sorted(want)


def test_gaps_run_from_last_token_plus_guard_to_next_send():
    records = [
        make_record(0, t_arrival=0.0, latency_s=1.0, deadline=3.0),
        make_record(1, t_arrival=5.0, latency_s=0.5, deadline=8.0),
        RequestRecord.overwritten(
            2, 6.0, 9.0, "t", engine="test", model="test", quant="test", power_mode="120W"
        ),
        make_record(3, t_arrival=9.0, latency_s=0.5, deadline=12.0),
    ]
    # Record 2 was never sent, so the gap is from record 1's answer to record 3's send.
    assert gap_intervals(records) == [
        (1.0 + GAP_GUARD_S, 5.0),
        (5.5 + GAP_GUARD_S, 9.0),
    ]


def test_load_between_requests_counts_only_gap_samples():
    # Four 1 s requests every 3 s: gaps [2, 3), [5, 6) and [8, 9), ten 0.1 s samples each.
    records = [make_record(i, 3.0 * i, 1.0, deadline=3.0 * i + 3.0) for i in range(4)]
    util = [(t / 10, 2.0) for t in range(120)]  # 0.0 .. 11.9 s, all quiet
    util[25] = (2.5, 60.0)  # in a gap: over the limit
    util[35] = (3.5, 60.0)  # between requests but outside every gap (the guard): not counted
    manifest = {"preflight": {"gpu_load_limit_pct": 10.0}, "tenancy": {"tenants": 1}}
    load = load_between_requests(manifest, records, util)
    assert load["n_gap_samples"] == 30
    assert load["n_over_limit"] == 1 and load["peak_pct"] == 60.0
    assert load["verdict"] == "contaminated"


def test_per_miss_gpu_load_is_the_load_over_the_frames_window():
    device = DeviceTrace([DeviceSample(t=0.0, gpu_w=1.0, board_w=1.0, gpu_mhz=1000.0)])
    late = make_record(0, t_arrival=0.0, latency_s=4.0, deadline=3.0)
    util = [(t * 0.5, float(t)) for t in range(20)]  # 0.0 .. 9.5 s, load = 2 * t_seconds
    (row,) = miss_rows([late], device, util, None)
    window = [u for t, u in util if late.t_send <= t <= late.t_done]
    assert row["gpu_load_max_pct"] == max(window)
    assert row["gpu_load_mean_pct"] == pytest.approx(round(sum(window) / len(window), 1))


@pytest.mark.parametrize(
    "manifest,expected",
    [
        ({}, "completed"),
        ({"complete": True}, "completed"),
        ({"complete": False}, "max_minutes"),  # what the controller wrote before stop_reason
        ({"aborted": INTERRUPT, "complete": False}, "aborted"),
        ({"stop_reason": "max_minutes", "complete": False}, "max_minutes"),
        ({"skipped": "gpu_busy", "complete": False}, None),  # measured nothing
    ],
)
def test_stop_reason_is_read_from_the_manifest_or_its_older_fields(manifest, expected):
    assert stop_reason(manifest) == expected


def make_max_minutes_cell(raw, name, *, complete):
    """A cell of four frames on a 3 s period, all on time. `complete=False` is one the
    time limit stopped: the manifest asked for ten frames and only four were sent."""
    cell = write_cell(raw / name)
    manifest = json.loads((cell / "manifest.json").read_text())
    manifest["frames_requested"] = 4 if complete else 10
    manifest["complete"] = complete
    if not complete:
        manifest["stop_reason"] = "max_minutes"
    (cell / "manifest.json").write_text(json.dumps(manifest))
    return cell


def test_a_max_minutes_cell_counts_the_frames_it_sent_in_report_and_partition(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cell = make_max_minutes_cell(raw, "stopped", complete=False)
    out = tmp_path / "out"
    collect([cell], out)

    summary = report(cell)
    assert summary["stop_reason"] == "max_minutes"
    assert summary["deadline_misses"]["of"] == 4  # not the 10 the manifest asked for
    rows, frames = partition.cell_rows(results.load(out))
    assert rows[0]["scheduled"] == 4
    (deadline,) = partition.deadline_rows(rows, frames, None)
    assert deadline["scheduled"] == 4 and deadline["misses"] == 0


def test_a_completed_cell_counts_the_same_frames_in_report_and_partition(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cell = make_max_minutes_cell(raw, "full", complete=True)
    # One frame of the four was overwritten: a miss in both readers, at D = T.
    records = read_records(cell / "records.jsonl")
    records[2] = RequestRecord.overwritten(
        2, 6.0, 9.0, "t", engine="test", model="test", quant="test", power_mode="120W"
    )
    write_records(cell / "records.jsonl", records)
    out = tmp_path / "out"
    collect([cell], out)

    summary = report(cell)
    rows, frames = partition.cell_rows(results.load(out))
    (deadline,) = partition.deadline_rows(rows, frames, None)
    assert rows[0]["scheduled"] == summary["deadline_misses"]["of"] == 4
    assert deadline["misses"] == summary["deadline_misses"]["missed"] == 1


def test_report_and_compare_give_a_cell_the_same_summary(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cells = {
        "full": write_cell(raw / "full"),
        "interrupted": write_cell(raw / "interrupted", aborted=INTERRUPT, last_frame_fails=True),
        "stopped": make_max_minutes_cell(raw, "stopped", complete=False),
        "burst": write_cell(raw / "burst", burst_at=5.5),
    }
    out = tmp_path / "out"
    collect(list(cells.values()), out)
    loaded = results.load(out)
    for name, cell in cells.items():
        from_directory = report(cell)
        from_folder = compare.cell_summary(loaded, loaded.cell(name))
        # JSON, so that a cell with no power samples (NaN energy) still compares equal.
        assert json.dumps(from_folder, sort_keys=True) == json.dumps(
            from_directory, sort_keys=True
        ), name


def test_the_measured_cell_for_analysis_excludes_control_startup(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    cell = write_cell(raw / "c")
    records = read_records(cell / "records.jsonl")
    for r in records:
        r.control_tick = 0 if r.req_id == 0 else 1  # tick 0 is the bootstrap, the rest refills
    write_records(cell / "records.jsonl", records)
    data = analysis.CellData.from_dir(cell)
    assert [r.req_id for r in data.measured] == [1, 2, 3]


def test_tables_print_a_missing_value_blank_and_take_keys_or_getters():
    rows = [{"cell": "a", "p50": 1.5, "p99": None}]
    columns = [
        ("cell", "cell"),
        ("p50 ms", "p50"),
        ("p99 ms", "p99"),
        ("twice", lambda r: 2 * r["p50"]),
    ]
    assert markdown_table(rows, columns) == (
        "| cell | p50 ms | p99 ms | twice |\n|---|---|---|---|\n| a | 1.5 |  | 3.0 |\n"
    )


def test_a_long_cell_is_analysed_in_linear_time():
    # One hour of samples at 10 ms, a frame every 3 s, and 100 ms GPU-load samples.
    # Before the lookups were indexed this cell took seconds: clock_at rebuilt a mask
    # over every sample, and the gap check scanned every load sample for every gap.
    # The budget is loose on purpose; it catches a return to quadratic work, not noise.
    samples = [
        DeviceSample(
            t=i * 0.01,
            gpu_w=10.0,
            board_w=30.0,
            gpu_mhz=315.0 if (i * 0.01) % 3.0 < 0.2 else 1386.0,
            memory_mhz=3200.0 if i % 10 == 0 else None,
        )
        for i in range(360_000)
    ]
    records = [
        make_record(
            i, t_arrival=3.0 * i, latency_s=3.5 if i % 10 == 0 else 2.4, deadline=3.0 * i + 3.0
        )
        for i in range(1200)
    ]  # every tenth frame is late, so the per-miss table has rows
    util = [(i * 0.1, 1.0) for i in range(36_000)]
    manifest = {"preflight": {"gpu_load_limit_pct": 10.0}, "tenancy": {"tenants": 1}}
    start = time.perf_counter()
    device = DeviceTrace(samples)
    analysis.cell_metrics(manifest, records, device, [])
    load_between_requests(manifest, records, util)
    miss_rows(records, device, util, None)
    elapsed = time.perf_counter() - start
    assert elapsed < 2.0, f"analysis took {elapsed:.2f} s for a one-hour cell"



def test_engine_summary_keeps_legacy_unknown_and_late_application_outcome():
    from dataclasses import replace

    legacy = make_record(0, t_arrival=10.0, latency_s=2.0, deadline=11.0)
    trace = DeviceTrace([])
    old = analysis.summarize([legacy], trace)
    assert "inference_latency_ms" not in old
    hooked = replace(legacy, t_engine_submit=10.4, t_engine_start=10.5, t_engine_ready=10.7)
    summary = analysis.summarize([hooked, replace(legacy, req_id=1)], trace)
    assert summary["n_inference_intervals"] == 1
    assert summary["inference_latency_ms"]["p99"] == pytest.approx(300.0)
    assert summary["latency_ms"] == old["latency_ms"]
    assert summary["deadline_misses"]["missed"] == 2
