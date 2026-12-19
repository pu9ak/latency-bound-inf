import json
import math
from pathlib import Path

import pytest

from harness.analysis import (
    DeviceTrace,
    breakdown,
    cut_short_by_interrupt,
    interruption,
    load_cell,
    percentiles_ms,
    stages_ms,
    summarize,
    tail_by_stage,
    wilson_interval,
)
from harness.device import DeviceSample
from harness.records import RequestRecord, read_records, write_records
from harness.report import report

FIXTURES = Path(__file__).parent / "fixtures"


def flat_trace(n_samples: int, gpu_w: float = 10.0, board_w: float = 30.0, **clocks):
    """Constant power (and clocks, if given) every 10 ms from t = 0."""
    return DeviceTrace(
        [DeviceSample(t=i * 0.01, gpu_w=gpu_w, board_w=board_w, **clocks) for i in range(n_samples)]
    )


def make_record(req_id, t_arrival, latency_s, deadline=None, error=None):
    t_last = None if error else t_arrival + latency_s
    return RequestRecord(
        req_id=req_id,
        t_arrival=t_arrival,
        t_send=t_arrival,
        t_first_token=t_last,
        t_last_token=t_last,
        deadline=deadline,
        n_prompt_tokens=288,
        n_output_tokens=4,
        output_text="Field",
        engine_prompt_ms=None,
        engine_decode_ms=None,
        engine="test",
        model="test",
        quant="test",
        power_mode="120W",
        error=error,
    )


def test_wilson_interval_known_values():
    # Reference values from the closed-form Wilson score interval at z = 1.96.
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert wilson_interval(5, 10) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    assert wilson_interval(10, 10) == pytest.approx((0.7225, 1.0), abs=1e-4)


def test_wilson_interval_no_trials_is_uninformative():
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_percentiles_ms_on_a_known_tail():
    # 99 requests at 1 s and one at 2 s.
    stats = percentiles_ms([1.0] * 99 + [2.0])
    assert stats["p50"] == 1000.0
    assert stats["max"] == 2000.0
    assert 1000.0 < stats["p99"] <= 2000.0


def test_energy_of_constant_power_is_power_times_time():
    trace = flat_trace(201, gpu_w=20.0, board_w=40.0)
    assert trace.energy_j("gpu", 0.5, 1.5) == pytest.approx(20.0)
    assert trace.energy_j("board", 0.5, 1.5) == pytest.approx(40.0)


def test_energy_with_no_samples_in_window_is_nan():
    trace = flat_trace(1, gpu_w=20.0, board_w=40.0)
    assert math.isnan(trace.energy_j("gpu", 5.0, 6.0))


def test_summarize_counts_late_and_failed_requests_as_misses():
    records = [
        make_record(0, t_arrival=0.0, latency_s=0.5, deadline=1.0),  # on time
        make_record(1, t_arrival=1.0, latency_s=1.5, deadline=2.0),  # late
        make_record(2, t_arrival=2.0, latency_s=0.0, deadline=3.0, error="timeout"),  # failed
    ]
    summary = summarize(records, flat_trace(400))

    assert summary["n_errors"] == 1
    assert summary["deadline_misses"]["missed"] == 2
    assert summary["deadline_misses"]["of"] == 3
    assert summary["latency_ms"]["max"] == pytest.approx(1500.0)
    # Two answered requests between first send (0.0) and last answer (2.5).
    assert summary["throughput_rps"] == pytest.approx(2 / 2.5, abs=1e-4)
    assert summary["energy_per_request_j"]["gpu"] == pytest.approx(10.0, abs=0.1)


def test_summarize_throughput_mode_has_no_deadline_section():
    records = [make_record(i, t_arrival=float(i), latency_s=1.0) for i in range(5)]
    summary = summarize(records, flat_trace(700))
    assert "deadline_misses" not in summary
    assert summary["throughput_rps"] == pytest.approx(1.0)


def test_summarize_robot_records_without_tokens():
    # A policy returns its whole chunk at once: no first token, stage timings instead.
    records = []
    for i in range(4):
        record = make_record(i, t_arrival=float(i), latency_s=0.2, deadline=float(i) + 1.0)
        record.t_first_token = None
        record.engine_stages_ms = {"preprocess": 10.0, "inference": 150.0, "postprocess": 5.0}
        records.append(record)
    summary = summarize(records, flat_trace(500))

    assert "time_to_first_token_ms" not in summary
    assert summary["engine_ms"]["p50"] == 165.0
    assert summary["stages_ms"]["outside_engine"]["p50"] == pytest.approx(35.0)
    assert summary["stages_ms"]["inference"]["p50"] == 150.0
    assert summary["deadline_misses"]["missed"] == 0


def test_overwritten_frames_count_as_misses_at_every_deadline():
    from harness.analysis import miss_rate_at, miss_rate_curve

    records = [
        make_record(0, t_arrival=0.0, latency_s=0.5, deadline=1.0),
        make_record(1, t_arrival=1.0, latency_s=1.5, deadline=2.0),
        RequestRecord.overwritten(
            2, 2.0, 3.0, "t", engine="e", model="m", quant="q", power_mode="p"
        ),
    ]
    assert miss_rate_at(records, 0.4) == 1.0
    assert miss_rate_at(records, 1.0) == pytest.approx(2 / 3)
    assert miss_rate_at(records, 10.0) == pytest.approx(1 / 3)
    deadlines, rates = miss_rate_curve(records, 3.0, n_points=4)
    assert list(deadlines) == [0.0, 1.0, 2.0, 3.0]
    assert rates[-1] == pytest.approx(1 / 3)

    summary = summarize(records, flat_trace(300, gpu_w=1.0, board_w=2.0, gpu_mhz=900.0))
    assert summary["outcomes"] == {"ok": 2, "overwritten": 1, "error": 0}
    assert summary["deadline_misses"]["missed"] == 2
    assert summary["deadline_misses"]["by_reason"] == {"late": 1, "overwritten": 1, "error": 0}
    assert summary["gpu_mhz"]["mean"] == 900.0
    assert summary["waiting_ms"]["max"] == 0.0


def test_summary_of_a_cell_with_nothing_answered_has_only_counts():
    records = [
        RequestRecord.overwritten(
            0, 0.0, 1.0, "t", engine="e", model="m", quant="q", power_mode="p"
        )
    ]
    summary = summarize(records, DeviceTrace([]))
    assert summary["outcomes"]["overwritten"] == 1
    assert "latency_ms" not in summary
    assert summary["deadline_misses"]["missed"] == 1  # no answer is a miss


def write_cell(cell_dir, burst_at=None, tenants=1, aborted=None, last_frame_fails=False):
    """Four 1 s requests every 3 s, load samples every 0.1 s, limit 10 %.

    Our requests run at 90 %, and nvidia-smi keeps showing that for 0.5 s after
    each one ends, as on the Thor (guarded). Between requests the GPU idles at
    2 %, unless a burst of 60 % is at `burst_at`. Every frame has D = T = 3 s.
    `aborted` goes into the manifest as the controller writes it after a stop;
    with `last_frame_fails`, a fifth frame at 12 s gets no answer.
    """
    cell_dir.mkdir()
    manifest = {
        "cell_id": "c",
        "cadence_s": 3.0,
        "co_runner": "none",
        "preflight": {"gpu_load_limit_pct": 10.0, "attempts": [{"attempt": 1, "verdict": "pass"}]},
        "tenancy": {"tenants": tenants},
        "frames_requested": 10,
    }
    if aborted is not None:
        manifest["aborted"] = aborted
    (cell_dir / "manifest.json").write_text(json.dumps(manifest))
    records = [make_record(i, 3.0 * i, 1.0, deadline=3.0 * i + 3.0) for i in range(4)]
    if last_frame_fails:
        error = "ConnectError('All connection attempts failed')"
        records.append(make_record(4, 12.0, None, deadline=15.0, error=error))
    write_records(cell_dir / "records.jsonl", records)
    (cell_dir / "power.csv").write_text("t,gpu_w,board_w,gpu_mhz,memory_mhz\n")
    rows = ["t,gpu_util_pct"]
    for i in range(120):
        t = round(i * 0.1, 1)
        busy = t % 3 <= 1.5  # in a request, or its 0.5 s tail
        rows.append(f"{t},{60 if t == burst_at else 90 if busy else 2}")
    (cell_dir / "gpu_util.csv").write_text("\n".join(rows) + "\n")
    return cell_dir


def test_quiet_gaps_between_requests_are_clean(tmp_path):
    load = report(write_cell(tmp_path / "cell"))["gpu_load_between_requests"]
    # Gaps [2, 3), [5, 6), [8, 9): 10 samples each; the 0.5 s tails are guarded out.
    assert load == {
        "limit_pct": 10.0,
        "n_gap_samples": 30,
        "n_over_limit": 0,
        "peak_pct": 2.0,
        "verdict": "clean",
    }


def test_a_burst_in_a_gap_contaminates_the_cell(tmp_path):
    load = report(write_cell(tmp_path / "cell", burst_at=5.5))["gpu_load_between_requests"]
    assert load["verdict"] == "contaminated"
    assert load["n_over_limit"] == 1 and load["peak_pct"] == 60.0


def test_a_multi_tenant_cell_is_not_applicable(tmp_path):
    cell = write_cell(tmp_path / "cell", burst_at=5.5, tenants=3)
    load = report(cell)["gpu_load_between_requests"]
    assert load["verdict"] == "not applicable" and "other tenants" in load["reason"]


def test_stages_add_up_to_the_latency():
    record = make_record(0, t_arrival=10.0, latency_s=0.25)
    record.t_send = 10.01  # waited 10 ms in the mailbox
    record.engine_stages_ms = {"preprocess": 20.0, "inference": 200.0, "postprocess": 5.0}
    stages = stages_ms(record)
    assert stages["wait"] == pytest.approx(10.0)
    assert stages["outside_engine"] == pytest.approx(15.0)
    assert sum(stages.values()) == pytest.approx(record.latency_s * 1000)


def test_llama_stages_add_up_and_a_frame_without_engine_timing_still_does():
    record = make_record(0, t_arrival=10.0, latency_s=1.6)
    record.t_send = 10.002
    record.engine_prompt_ms, record.engine_decode_ms = 1400.0, 0.001
    assert list(stages_ms(record)) == ["wait", "prompt", "decode", "outside_engine"]
    assert sum(stages_ms(record).values()) == pytest.approx(1600.0)

    record.engine_prompt_ms = record.engine_decode_ms = None  # the server sent no timings
    assert list(stages_ms(record)) == ["wait", "outside_engine"]
    assert sum(stages_ms(record).values()) == pytest.approx(1600.0)


def test_tail_is_attributed_to_the_stage_that_grew():
    # 99 requests at 200 ms of inference; one where inference took 300 ms.
    records = []
    for i in range(100):
        inference_ms = 300.0 if i == 42 else 200.0
        record = make_record(i, t_arrival=float(i), latency_s=(inference_ms + 10.0) / 1000)
        record.engine_stages_ms = {"preprocess": 10.0, "inference": inference_ms}
        records.append(record)
    tail = tail_by_stage(records)
    assert tail["n_slowest"] == 1
    assert tail["slowest_1pct_mean_minus_median"] == pytest.approx(100.0)
    assert tail["by_stage"]["inference"] == pytest.approx(100.0)
    assert tail["by_stage"]["preprocess"] == pytest.approx(0.0)


def test_overwritten_frames_are_misses_but_not_part_of_the_tail():
    # 99 frames served in 1 s and one in 1.5 s, all on time; 20 overwritten, with no stages.
    records = [
        make_record(i, float(i), 1.5 if i == 7 else 1.0, deadline=i + 2.0) for i in range(100)
    ]
    static = {"engine": "e", "model": "m", "quant": "q", "power_mode": "p"}
    records += [
        RequestRecord.overwritten(100 + i, 100.0 + i, 102.0 + i, "t", **static) for i in range(20)
    ]
    summary = summarize(records, flat_trace(13000))

    assert summary["deadline_misses"]["missed"] == 20
    assert summary["deadline_misses"]["by_reason"]["overwritten"] == 20
    assert summary["tail_ms"]["n_slowest"] == 1  # 1% of the 100 served frames, not of 120
    assert summary["tail_ms"]["slowest_1pct_mean_minus_median"] == pytest.approx(500.0)
    assert summary["tail_ms"]["by_stage"]["outside_engine"] == pytest.approx(500.0)


def test_gpu_clock_lookups():
    # Clock low until t = 1 s, then high.
    trace = DeviceTrace(
        [
            DeviceSample(t=i * 0.01, gpu_w=10.0, board_w=30.0, gpu_mhz=315.0 if i < 100 else 1386.0)
            for i in range(300)
        ]
    )
    assert trace.clock_at("gpu", 0.995) == 315.0
    assert trace.clock_at("gpu", 1.0) == 1386.0
    assert trace.median_clock("gpu", 0.5, 2.5) == 1386.0
    assert math.isnan(trace.clock_at("gpu", -1.0))  # before the first sample


def test_each_frame_gets_the_clock_at_its_send_and_during_it():
    # The governor has the GPU at 315 MHz while idle and 1575 MHz from t = 2.05 s on.
    trace = DeviceTrace(
        [
            DeviceSample(
                t=i * 0.01,
                gpu_w=10.0,
                board_w=30.0,
                gpu_mhz=315.0 if i < 205 else 1575.0,
                memory_mhz=665.6,
            )
            for i in range(400)
        ]
    )
    record = make_record(0, t_arrival=2.0, latency_s=1.0, deadline=3.0)  # sent at 2.0 s
    row = breakdown(record, trace)
    assert row["gpu_at_send"] == 315.0
    assert row["gpu_during"] == 1575.0
    assert row["memory_during"] == 665.6
    assert row["wait"] == 0.0 and row["outside_engine"] == pytest.approx(1000.0)

    summary = summarize([record], trace)
    assert summary["clock_mhz"]["gpu_at_send"]["p50"] == 315.0
    assert summary["clock_mhz"]["gpu_during"]["slowest_1pct_mean"] == 1575.0


def test_cells_without_clock_samples_have_no_clock_section():
    records = [make_record(i, t_arrival=float(i), latency_s=1.0) for i in range(5)]
    assert "clock_mhz" not in summarize(records, flat_trace(700))


# What harness.report on main (commit c2faa2d) wrote for the two saved runs on
# 2026-11-04. The fixtures keep every record and run.json; their power.csv is
# only the header, to keep large logs out of git, so energy is not checked here
# (the synthetic tests above cover it; it matched c2faa2d on the full runs).
SAVED_RUNS = {
    "a1-latency-20261012-210527": {
        "latency_ms": {"p50": 1659.1, "p99": 1669.6, "p99_over_p50": 1.006, "max": 1671.4},
        "stages_ms": {
            "wait": {"p50": 0.9, "p99": 2.0, "p99_over_p50": 2.399, "max": 2.1},
            "prompt": {"p50": 1403.2, "p99": 1409.6, "p99_over_p50": 1.005, "max": 1409.8},
            "decode": {"p50": 74.9, "p99": 78.4, "p99_over_p50": 1.047, "max": 79.7},
            "outside_engine": {"p50": 180.6, "p99": 188.3, "p99_over_p50": 1.042, "max": 189.2},
        },
        "tail_ms": {
            "n_slowest": 1,
            "slowest_1pct_mean_minus_median": 12.4,
            "by_stage": {"wait": -0.0, "prompt": 1.8, "decode": 4.9, "outside_engine": 5.3},
        },
        "missed": 0,
        "of": 100,
    },
    "b1-smolvla-latency-20261012-203731": {
        "latency_ms": {"p50": 289.2, "p99": 305.6, "p99_over_p50": 1.057, "max": 305.8},
        "stages_ms": {
            "wait": {"p50": 0.7, "p99": 1.4, "p99_over_p50": 2.094, "max": 1.4},
            "preprocess": {"p50": 5.2, "p99": 7.3, "p99_over_p50": 1.401, "max": 7.4},
            "inference": {"p50": 283.8, "p99": 299.2, "p99_over_p50": 1.054, "max": 299.5},
            "postprocess": {"p50": 0.1, "p99": 0.1, "p99_over_p50": 1.372, "max": 0.2},
            "outside_engine": {"p50": 0.3, "p99": 0.9, "p99_over_p50": 2.625, "max": 0.9},
        },
        "tail_ms": {
            "n_slowest": 1,
            "slowest_1pct_mean_minus_median": 16.6,
            "by_stage": {
                "wait": 0.7,
                "preprocess": -0.7,
                "inference": 15.8,
                "postprocess": 0.0,
                "outside_engine": -0.0,
            },
        },
        "missed": 0,
        "of": 20,
    },
}


@pytest.mark.parametrize("run", sorted(SAVED_RUNS))
def test_saved_runs_from_the_older_runner_give_the_same_report(run):
    expected = SAVED_RUNS[run]
    summary = report(FIXTURES / run)  # run.json, no manifest, no clocks
    for key in ("latency_ms", "stages_ms", "tail_ms"):
        assert summary[key] == expected[key], key
    assert summary["deadline_misses"]["missed"] == expected["missed"]
    assert summary["deadline_misses"]["of"] == expected["of"]
    assert "clock_mhz" not in summary


@pytest.mark.parametrize("run", sorted(SAVED_RUNS))
def test_saved_runs_stages_add_up_to_each_latency(run):
    _, records, _ = load_cell(FIXTURES / run)
    for record in records:
        assert sum(stages_ms(record).values()) == pytest.approx(record.latency_s * 1000)


def test_clock_at_send_skips_samples_without_that_clock():
    # The memory clock is read every 10th sample, as with memory_clock_interval_s = 0.1.
    trace = DeviceTrace(
        [
            DeviceSample(
                t=i * 0.01,
                gpu_w=10.0,
                board_w=30.0,
                gpu_mhz=315.0,
                memory_mhz=(2750.0 if i < 100 else 3200.0) if i % 10 == 0 else None,
            )
            for i in range(300)
        ]
    )
    assert trace.clock_at("memory", 0.555) == 2750.0
    assert trace.clock_at("memory", 1.055) == 3200.0
    assert math.isnan(trace.clock_at("memory", -0.5))


def test_time_for_the_clock_to_reach_a_value():
    trace = DeviceTrace(
        [
            DeviceSample(t=i * 0.01, gpu_w=10.0, board_w=30.0, gpu_mhz=315.0 if i < 120 else 1386.0)
            for i in range(300)
        ]
    )
    assert trace.time_to_reach("gpu", 1.0, 2.0, 1386.0) == pytest.approx(0.2)
    assert math.isnan(trace.time_to_reach("gpu", 0.0, 1.0, 1386.0))


INTERRUPT = "KeyboardInterrupt()"


def test_an_interrupted_cell_says_so_and_its_cut_short_frame_is_not_a_miss(tmp_path):
    cell = write_cell(tmp_path / "cell", aborted=INTERRUPT, last_frame_fails=True)
    misses_csv = tmp_path / "misses.csv"
    summary = report(cell, misses_csv=misses_csv)
    assert summary["interrupted"] == {
        "aborted": INTERRUPT,
        "frames_sent": 5,
        "frames_requested": 10,
        "cut_short_by_interrupt": [4],
    }
    assert summary["outcomes"] == {"ok": 4, "overwritten": 0, "error": 1}  # the raw counts
    misses = summary["deadline_misses"]
    assert (misses["missed"], misses["of"], misses["cut_short_by_interrupt"]) == (0, 4, 1)
    assert sum(misses["by_cause"].values()) == misses["missed"]
    assert summary["miss_rate_at_cadence"] == 0.0
    assert misses_csv.read_text().count("\n") == 1  # header only
    assert len(read_records(cell / "records.jsonl")) == 5  # nothing removed from the log


def test_a_failed_frame_in_a_cell_that_ran_to_the_end_is_still_a_miss(tmp_path):
    summary = report(write_cell(tmp_path / "cell", last_frame_fails=True))
    assert "interrupted" not in summary
    misses = summary["deadline_misses"]
    assert (misses["missed"], misses["of"]) == (1, 5)
    assert misses["by_cause"]["unknown"] == 1
    assert "cut_short_by_interrupt" not in misses
    assert summary["miss_rate_at_cadence"] == 0.2


def test_only_the_errors_after_the_last_answer_are_cut_short():
    records = [
        make_record(0, 0.0, None, deadline=3.0, error="boom"),  # the run recovered: a real miss
        make_record(1, 3.0, 1.0, deadline=6.0),
        make_record(2, 6.0, None, deadline=9.0, error="ConnectError"),
        make_record(3, 9.0, None, deadline=12.0, error="ConnectError"),
    ]
    assert cut_short_by_interrupt({"aborted": INTERRUPT}, records) == [2, 3]
    assert cut_short_by_interrupt({}, records) == []
    assert interruption({}, records) is None
    misses = summarize(records, DeviceTrace([]), [2, 3])["deadline_misses"]
    assert (misses["missed"], misses["of"], misses["cut_short_by_interrupt"]) == (1, 2, 2)


def test_an_interrupted_cell_with_no_failed_frame_cuts_nothing_short(tmp_path):
    summary = report(write_cell(tmp_path / "cell", aborted=INTERRUPT))
    assert summary["interrupted"]["cut_short_by_interrupt"] == []
    assert summary["interrupted"]["frames_sent"] == 4
    assert summary["deadline_misses"]["of"] == 4


def test_report_passes_scored_records_to_latency_cdf(tmp_path, monkeypatch):
    from harness import report as report_module

    cell = write_cell(tmp_path / "cell", aborted=INTERRUPT, last_frame_fails=True)
    seen = {}

    def capture_cdf(records, deadline_s, path):
        seen["cdf"] = [r.req_id for r in records]

    def capture_miss_curve(records, cadence_s, path):
        seen["miss_curve"] = [r.req_id for r in records]

    monkeypatch.setattr(report_module, "plot_latency_cdf", capture_cdf)
    monkeypatch.setattr(report_module, "plot_miss_rate_vs_deadline", capture_miss_curve)
    monkeypatch.setattr(report_module, "plot_timeline", lambda *a, **k: None)
    report(cell, figures_dir=tmp_path / "plots")
    assert seen["cdf"] == seen["miss_curve"] == [0, 1, 2, 3]
