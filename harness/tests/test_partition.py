"""harness.partition: SM counts, prediction errors, deadline counts and clocks of S4 cells."""

import json
import sys

import pytest

from harness import partition, results
from harness.analysis import DeviceTrace
from harness.collect import collect
from harness.device import DeviceSample
from harness.records import RequestRecord, write_records

MASK = "17353\n"


def record(req_id, t_arrival, service_s, engine_ms, deadline_s=10.0, answered=True):
    t_done = t_arrival + service_s if answered else None
    return RequestRecord(
        req_id=req_id,
        t_arrival=t_arrival,
        t_send=t_arrival,
        t_first_token=t_done,
        t_last_token=t_done,
        deadline=t_arrival + deadline_s,
        n_prompt_tokens=301,
        n_output_tokens=1 if answered else None,
        output_text="keep" if answered else "",
        engine_prompt_ms=engine_ms if answered else None,
        engine_decode_ms=0.0 if answered else None,
        engine="llama.cpp@test",
        model="gemma-3-4b-it",
        quant="QAT Q4_0",
        power_mode="120W",
        error=None if answered else "ReadTimeout",
    )


def write_cell(
    raw,
    name,
    service_s,
    sharing="timeslice",
    sms=None,
    tenants=1,
    load="none",
    wall_start="2026-12-05T01:00:00-05:00",
    n_frames=4,
    frames_requested=None,
    unanswered=(),
):
    """A cell of frames every 10 s. The GPU idles at 315 MHz and runs at 1386 MHz
    from 0.2 s after each send until the answer; the memory clock is read every 10th sample."""
    cell_dir = raw / name
    cell_dir.mkdir()
    tenancy = {"tenants": tenants, "load": load, "sharing": sharing}
    if sharing == "mps-partitioned":
        split = [sms, 4, 2][:tenants] if tenants > 1 else [sms]
        tenancy |= {"sms_per_tenant": sms, "sms_verified": split, "gpu_sms": 12}
    manifest = {
        "cell_id": name,
        "cadence_s": 10.0,
        "frames_requested": frames_requested or n_frames,
        "wall_start": wall_start,
        "co_runner": "none",
        "device": {"gpu_pg_mask": MASK},
        "tenancy": tenancy,
    }
    (cell_dir / "manifest.json").write_text(json.dumps(manifest))
    records = [
        record(i, 10.0 * i, service_s, service_s * 1000 - 100, answered=i not in unanswered)
        for i in range(n_frames)
    ]
    write_records(cell_dir / "records.jsonl", records)
    rows = ["t,gpu_w,board_w,gpu_mhz,memory_mhz"]
    for k in range(int(10 * n_frames / 0.01)):
        t = round(k * 0.01, 2)
        busy = 0.2 <= round(t % 10, 2) < service_s
        memory = ("3200.0" if busy else "2750.0") if k % 10 == 0 else ""
        rows.append(f"{t},5.0,30.0,{1386.0 if busy else 315.0},{memory}")
    (cell_dir / "power.csv").write_text("\n".join(rows) + "\n")
    return cell_dir


@pytest.fixture
def folder(tmp_path):
    """An S4-like folder: the full-device reference, 12/6-SM partitions, and three tenants."""
    raw = tmp_path / "raw"
    raw.mkdir()
    cells = [
        write_cell(raw, "alone", 2.4),
        write_cell(raw, "p12", 2.4, "mps-partitioned", 12, wall_start="2026-12-05T01:10:00-05:00"),
        write_cell(raw, "p6", 4.4, "mps-partitioned", 6, wall_start="2026-12-05T01:20:00-05:00"),
        write_cell(
            raw,
            "busy-6",
            4.5,
            "mps-partitioned",
            6,
            tenants=3,
            load="saturating",
            wall_start="2026-12-05T01:30:00-05:00",
        ),
        write_cell(
            raw,
            "busy-ts",
            6.0,
            tenants=3,
            load="saturating",
            wall_start="2026-12-05T01:40:00-05:00",
            n_frames=4,
            frames_requested=5,  # one frame never emitted
            unanswered=(2,),
        ),
    ]
    out = tmp_path / "results"
    collect(cells, out)
    return out


def by_id(rows):
    return {r["cell_id"]: r for r in rows}


def test_sm_counts_come_from_mps_or_from_same_mask_cells(folder):
    rows, _ = partition.cell_rows(results.load(folder))
    cells = by_id(rows)
    assert (cells["p6"]["sms"], cells["p6"]["sms_source"]) == (6, "MPS partition")
    # No MPS: the alone cell does not read the SM count, so it takes the partitioned cells'.
    assert cells["alone"]["sms"] == 12
    assert "same-mask" in cells["alone"]["sms_source"]
    assert [r["cell_id"] for r in rows] == ["alone", "p12", "p6", "busy-6", "busy-ts"]


def test_no_sm_count_without_a_partitioned_cell_on_the_same_mask():
    manifest = {"tenancy": {"sharing": "timeslice"}, "device": {"gpu_pg_mask": "512"}}
    assert partition.verified_sms(manifest, {"17353": 12}) == (None, "whole GPU, SM count unknown")
    unverified = {"tenancy": {"sharing": "mps-partitioned", "sms_per_tenant": 6}}
    assert partition.verified_sms(unverified, {}) == (None, "partition not verified")


def test_two_sm_counts_on_one_mask_is_an_error():
    manifests = {
        "a": {"tenancy": {"gpu_sms": 12}, "device": {"gpu_pg_mask": MASK}},
        "b": {"tenancy": {"gpu_sms": 20}, "device": {"gpu_pg_mask": MASK}},
    }
    with pytest.raises(ValueError, match="different SM counts"):
        partition.whole_gpu_sms(manifests)


def test_frame_row_times_and_clocks(folder):
    loaded = results.load(folder)
    row = partition.frame_rows(loaded, "p6")[1]
    assert row["frame_ms"] == pytest.approx(4400.0)
    assert row["engine_ms"] == pytest.approx(4300.0)
    assert row["outside_engine_ms"] == pytest.approx(100.0)
    assert row["gpu_at_send_mhz"] == 315.0
    assert row["gpu_during_mhz"] == 1386.0
    assert row["gpu_min_during_mhz"] == 315.0
    assert row["gpu_ramp_ms"] == pytest.approx(200.0)
    # The memory clock is read every 10th sample; the reading at the send is the idle one.
    assert row["memory_at_send_mhz"] == 2750.0
    assert row["memory_during_mhz"] == 3200.0


def test_unanswered_frame_has_no_times():
    trace = DeviceTrace([DeviceSample(t=0.0, gpu_w=1.0, board_w=1.0, gpu_mhz=315.0)])
    row = partition.frame_row(record(0, 0.0, 1.0, 900.0, answered=False), trace)
    assert row == {"req_id": 0, "outcome": "error"}


def test_frame_row_matches_report_stages_on_scheduled_records():
    from harness.analysis import stages_ms

    rec = RequestRecord(
        req_id=0,
        t_arrival=10.005,
        t_send=10.015,
        t_first_token=11.0,
        t_last_token=11.0,
        deadline=12.0,
        n_prompt_tokens=301,
        n_output_tokens=1,
        output_text="keep",
        engine_prompt_ms=900.0,
        engine_decode_ms=0.0,
        engine="llama.cpp@test",
        model="m",
        quant="q",
        power_mode="120W",
        t_scheduled=10.0,
        timing="scheduled",
        t_usable=11.05,
    )
    trace = DeviceTrace([DeviceSample(t=10.0, gpu_w=1.0, board_w=1.0, gpu_mhz=1386.0)])
    row = partition.frame_row(rec, trace)
    stages = stages_ms(rec)
    assert row["wait_ms"] == pytest.approx(stages["wait"])
    assert row["outside_engine_ms"] == pytest.approx(stages["outside_engine"])
    # publication (50 ms) is excluded from outside_engine_ms, matching analysis.stages_ms
    assert row["outside_engine_ms"] == pytest.approx(85.0)


def test_full_device_reference_and_inverse_sm_curve(folder):
    rows, _ = partition.cell_rows(results.load(folder))
    assert partition.full_device_reference(rows)["cell_id"] == "alone"
    assert partition.inverse_sm_ms(2400.0, 12, 6) == pytest.approx(4800.0)
    assert partition.full_device_reference([r for r in rows if r["cell_id"] != "alone"]) is None


def test_prediction_template_is_empty_and_never_overwritten(tmp_path):
    path = tmp_path / "predictions.csv"
    assert partition.write_prediction_template(path, [12, 6])
    lines = path.read_text().splitlines()
    assert lines[0].split(",") == partition.PREDICTION_COLUMNS
    assert lines[1:] == ["12,,,,,,", "6,,,,,,"]
    assert partition.read_predictions(path) == []  # nothing filled in
    assert not partition.write_prediction_template(path, [4])
    assert len(path.read_text().splitlines()) == 3


def test_prediction_error_is_measured_minus_predicted(folder, tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text(
        ",".join(partition.PREDICTION_COLUMNS)
        + "\n6,alone,p50,4800,4700,1/SM from 12,2026-12-05\n12,alone,p99,2300,,,2026-12-06\n"
    )
    rows, frames = partition.cell_rows(results.load(folder))
    errors = partition.prediction_errors(rows, frames, partition.read_predictions(path))
    # Only one-tenant cells: p6 at 6 SMs; alone and p12 at 12 SMs. busy-6 has neighbours.
    assert [(e["cell"], e["statistic"]) for e in errors] == [
        ("p6", "p50"),
        ("alone", "p99"),
        ("p12", "p99"),
    ]
    p6 = errors[0]
    assert p6["frame_error_ms"] == pytest.approx(4400.0 - 4800.0)  # faster than predicted
    assert p6["engine_error_ms"] == pytest.approx(4300.0 - 4700.0)
    assert p6["frames_over_prediction"] == 0
    assert p6["ran_before_prediction"] is False  # ran on the day it was written
    alone = errors[1]
    assert alone["frame_error_ms"] == pytest.approx(100.0)  # slower than predicted
    assert alone["engine_error_ms"] is None  # no engine prediction
    assert alone["frames_over_prediction"] == 4
    assert alone["ran_before_prediction"] is True


def test_an_unknown_statistic_is_refused(tmp_path):
    path = tmp_path / "predictions.csv"
    path.write_text(",".join(partition.PREDICTION_COLUMNS) + "\n6,,p90,4800,,,\n")
    with pytest.raises(ValueError, match="p90"):
        partition.read_predictions(path)


def test_spread_across_repeats():
    rows = [
        {"cell_id": "p6", "frame_p50": 4400.0, "frame_p99": 4460.0, "engine_p50": 4300.0},
        {"cell_id": "p6", "frame_p50": 4430.0, "frame_p99": 4470.0, "engine_p50": 4290.0},
        {"cell_id": "alone", "frame_p50": 2370.0, "frame_p99": 2400.0, "engine_p50": 2230.0},
    ]
    for row in rows:
        row.setdefault("engine_p99", None)
    spread = partition.repeat_spread(rows, {})
    assert len(spread) == 1
    assert spread[0]["frame_p50"] == "4400.0 to 4430.0"
    assert spread[0]["frame_p50_range"] == pytest.approx(30.0)
    assert spread[0]["engine_p99"] is None


def test_deadline_rows_count_unanswered_and_unsent_frames_as_misses(folder):
    rows, frames = partition.cell_rows(results.load(folder))
    table = by_id_deadline(partition.deadline_rows(rows, frames, [5.0]))
    ts = table["busy-ts"]
    # 5 scheduled: 3 answered at 6.0 s (late), 1 error, 1 never emitted.
    assert (ts["scheduled"], ts["unanswered"], ts["misses"]) == (5, 2, 5)
    assert ts["baseline"] is None  # it is the time-sliced cell
    busy6 = table["busy-6"]
    assert (busy6["scheduled"], busy6["misses"]) == (4, 0)
    assert busy6["baseline"] == "busy-ts"
    assert busy6["p50_minus_baseline_ms"] == pytest.approx(4500.0 - 6000.0)
    assert table["p6"]["baseline"] == "alone"
    assert table["p6"]["time_origin"] == "arrival" and table["p6"]["tenant"] == 0


def test_deadline_defaults_to_the_period(folder):
    rows, frames = partition.cell_rows(results.load(folder))
    assert {r["deadline_s"] for r in partition.deadline_rows(rows, frames, None)} == {10.0}


def by_id_deadline(rows):
    return {r["cell"]: r for r in rows}


def test_main_prints_tables_and_draws_figures(folder, tmp_path, monkeypatch, capsys):
    frames_dir = tmp_path / "frames"
    argv = ["partition", str(folder), "--deadline", "5", "--init-predictions"]
    monkeypatch.setattr(sys, "argv", [*argv, "--frames", str(frames_dir)])
    partition.main()
    printed = capsys.readouterr().out
    assert "| alone | 1 tenant, no MPS | 12 |" in printed
    assert "asked-for SM counts with no one-tenant cell: [20, 10, 4]" in printed
    assert "no predictions filled in yet" in printed
    assert (folder / "predictions.csv").read_text().splitlines()[1:] == ["12,,,,,,", "6,,,,,,"]
    for figure in ("sm_curve", "sharing_misses", "clocks"):
        assert (folder / "figures" / f"{figure}.png").exists()
    assert (frames_dir / "p6.csv").read_text().splitlines()[0].split(",") == partition.FRAME_COLUMNS


def test_setting_names_the_whole_partition_split(folder):
    cells = by_id(partition.cell_rows(results.load(folder))[0])
    assert cells["busy-6"]["setting"] == "3 tenants, MPS [6, 4, 2] SMs, saturating"
    assert cells["p6"]["setting"] == "1 tenant, MPS 6 SMs"
    assert cells["busy-ts"]["setting"] == "3 tenants, time-sliced, saturating"


def test_each_cell_gets_the_inverse_sm_value_from_the_reference(folder):
    cells = by_id(partition.cell_rows(results.load(folder))[0])
    # alone: frame p50 2400 ms, engine p50 2300 ms on 12 SMs.
    assert cells["p6"]["inverse_sm_frame_p50"] == pytest.approx(4800.0)
    assert cells["p6"]["inverse_sm_engine_p50"] == pytest.approx(4600.0)
    assert cells["alone"]["inverse_sm_frame_p50"] == pytest.approx(2400.0)


def test_inverse_sm_fit_recovers_a_and_b():
    points = [(n, 300.0 + 24000.0 / n) for n in (12, 10, 6, 4)]
    fit = partition.fit_inverse_sm(points)
    assert fit["a_ms"] == pytest.approx(300.0)
    assert fit["b_sm_ms"] == pytest.approx(24000.0)
    assert fit["se_a_ms"] == pytest.approx(0.0, abs=1e-6)
    assert fit["residuals_ms"] == pytest.approx([0, 0, 0, 0], abs=1e-6)


def test_inverse_sm_fit_errors_come_from_the_residuals():
    points = [(12, 2310.0), (10, 2700.0), (6, 4310.0), (4, 6300.0)]
    fit = partition.fit_inverse_sm(points)
    assert fit["dof"] == 2 and fit["se_a_ms"] > 0 and fit["se_b_sm_ms"] > 0
    assert sum(fit["residuals_ms"]) == pytest.approx(0.0, abs=1e-6)  # least squares with a constant
    # Two points: an exact fit with no standard errors; one SM count: no fit.
    assert partition.fit_inverse_sm([(12, 2300.0), (6, 4300.0)])["se_a_ms"] is None
    assert partition.fit_inverse_sm([(6, 4300.0), (6, 4310.0)]) is None


def test_admission_rule():
    assert partition.admission_sms(300.0, 24000.0, 4500.0) == pytest.approx(24000 / 4200)
    assert partition.admission_sms(300.0, 24000.0, 300.0) is None  # D <= a: no n is enough
    assert partition.round_up(5.71, 2) == 6
    assert partition.round_up(4.4, 2) == 6
    assert partition.round_up(6.0, 2) == 6
    assert partition.round_up(None, 2) is None


def test_fit_uses_one_tenant_cells_and_admission_rounds_to_chunks(folder):
    rows, _ = partition.cell_rows(results.load(folder))
    fits, residuals = partition.fit_rows(rows)
    assert [r["cell"] for r in residuals] == ["alone", "p12", "p6"]  # not the 3-tenant cells
    # alone and p12: 2400 ms on 12 SMs; p6: 4400 ms on 6 SMs -> a = 400, b = 24000.
    assert fits["frame_p50"]["a_ms"] == pytest.approx(400.0)
    assert fits["frame_p50"]["b_sm_ms"] == pytest.approx(24000.0)
    table = partition.admission_rows(fits["frame_p50"], [3.0, 0.3], chunk=2)
    assert table[0]["n"] == pytest.approx(round(24000 / 2600, 1))
    assert table[0]["chunks"] == 10
    assert table[1]["n"] is None and table[1]["chunks"] is None


def test_fit_residuals_line_up_when_a_cell_has_no_answers(folder):
    rows, _ = partition.cell_rows(results.load(folder))
    rows[0]["frame_p50"] = None  # the reference: no answered frame
    fits, residuals = partition.fit_rows(rows)
    by_cell = {r["cell"]: r for r in residuals}
    assert "frame_p50_residual" not in by_cell["alone"]
    for cell in ("p12", "p6"):  # two points: the fit goes through both
        assert by_cell[cell]["frame_p50_residual"] == pytest.approx(0.0)


def test_an_interrupted_cell_does_not_count_its_cut_short_frames(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    # Frames 2 and 3 fail after the last answer: the interrupt cut them short.
    cell = write_cell(raw, "cut", 2.4, n_frames=4, frames_requested=10, unanswered=(2, 3))
    manifest = json.loads((cell / "manifest.json").read_text())
    (cell / "manifest.json").write_text(json.dumps(manifest | {"aborted": "KeyboardInterrupt()"}))
    out = tmp_path / "results"
    collect([cell], out)
    rows, frames = partition.cell_rows(results.load(out))
    assert rows[0]["setting"] == "1 tenant, no MPS, interrupted"
    (row,) = partition.deadline_rows(rows, frames, [5.0])
    assert (row["scheduled"], row["unanswered"], row["cut_short"], row["misses"]) == (2, 0, 2, 0)
