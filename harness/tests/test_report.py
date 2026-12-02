import json
import math

import pytest

from harness.device import PowerSample
from harness.records import RequestRecord, write_records
from harness.report import energy_joules, percentiles_ms, report, summarize, wilson_interval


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
    samples = [PowerSample(t=i * 0.01, gpu_w=20.0, board_w=40.0) for i in range(201)]
    assert energy_joules(samples, 0.5, 1.5, "gpu_w") == pytest.approx(20.0)
    assert energy_joules(samples, 0.5, 1.5, "board_w") == pytest.approx(40.0)


def test_energy_with_no_samples_in_window_is_nan():
    samples = [PowerSample(t=0.0, gpu_w=20.0, board_w=40.0)]
    assert math.isnan(energy_joules(samples, 5.0, 6.0, "gpu_w"))


def test_summarize_counts_late_and_failed_requests_as_misses():
    records = [
        make_record(0, t_arrival=0.0, latency_s=0.5, deadline=1.0),  # on time
        make_record(1, t_arrival=1.0, latency_s=1.5, deadline=2.0),  # late
        make_record(2, t_arrival=2.0, latency_s=0.0, deadline=3.0, error="timeout"),  # failed
    ]
    power = [PowerSample(t=i * 0.01, gpu_w=10.0, board_w=30.0) for i in range(400)]
    summary = summarize(records, power)

    assert summary["n_errors"] == 1
    assert summary["deadline_misses"]["missed"] == 2
    assert summary["deadline_misses"]["of"] == 3
    assert summary["latency_ms"]["max"] == pytest.approx(1500.0)
    # Two answered requests between first send (0.0) and last answer (2.5).
    assert summary["throughput_rps"] == pytest.approx(2 / 2.5, abs=1e-4)
    assert summary["energy_per_request_j"]["gpu"] == pytest.approx(10.0, abs=0.1)


def test_summarize_throughput_mode_has_no_deadline_section():
    records = [make_record(i, t_arrival=float(i), latency_s=1.0) for i in range(5)]
    power = [PowerSample(t=i * 0.01, gpu_w=10.0, board_w=30.0) for i in range(700)]
    summary = summarize(records, power)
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
    power = [PowerSample(t=i * 0.01, gpu_w=10.0, board_w=30.0) for i in range(500)]
    summary = summarize(records, power)

    assert "time_to_first_token_ms" not in summary
    assert summary["engine_ms"]["p50"] == 165.0
    assert summary["outside_engine_ms"]["p50"] == pytest.approx(35.0)
    assert summary["deadline_misses"]["missed"] == 0


def test_overwritten_frames_count_as_misses_at_every_deadline():
    from harness.report import miss_rate_at, miss_rate_curve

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

    summary = summarize(
        records,
        [PowerSample(t=i * 0.01, gpu_w=1.0, board_w=2.0, gpu_mhz=900.0) for i in range(300)],
    )
    assert summary["outcomes"] == {"ok": 2, "overwritten": 1, "error": 0}
    assert summary["deadline_misses"]["missed"] == 2
    assert summary["gpu_mhz"]["mean"] == 900.0
    assert summary["waiting_ms"]["max"] == 0.0


def test_summary_of_a_cell_with_nothing_answered_has_only_counts():
    records = [
        RequestRecord.overwritten(
            0, 0.0, 1.0, "t", engine="e", model="m", quant="q", power_mode="p"
        )
    ]
    summary = summarize(records, [])
    assert summary["outcomes"]["overwritten"] == 1
    assert "latency_ms" not in summary


def write_cell(cell_dir, burst_at=None, tenants=1):
    """Four 1 s requests every 3 s, load samples every 0.1 s, limit 10 %.

    Our requests run at 90 %, and nvidia-smi keeps showing that for 0.5 s after
    each one ends, as on the Thor (guarded). Between requests the GPU idles at
    2 %, unless a burst of 60 % is at `burst_at`.
    """
    cell_dir.mkdir()
    manifest = {
        "cell_id": "c",
        "cadence_s": 3.0,
        "co_runner": "none",
        "preflight": {"gpu_load_limit_pct": 10.0, "attempts": [{"attempt": 1, "verdict": "pass"}]},
        "tenancy": {"tenants": tenants},
    }
    (cell_dir / "manifest.json").write_text(json.dumps(manifest))
    write_records(cell_dir / "records.jsonl", [make_record(i, 3.0 * i, 1.0) for i in range(4)])
    (cell_dir / "power.csv").write_text("t,gpu_w,board_w,gpu_mhz\n")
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
