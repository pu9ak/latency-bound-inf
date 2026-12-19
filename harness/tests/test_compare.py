"""compare carries harness.report's in-run GPU load check into the results table."""

import sys

from harness import compare, results
from harness.collect import collect
from harness.tests.test_report import write_cell


def run_compare(monkeypatch, folder, *flags):
    drawn = []
    monkeypatch.setattr(
        compare,
        "plot_miss_rate_curves",
        lambda loaded, path, leave_out=frozenset(): drawn.extend(
            c["cell"] for c in loaded.cells if c["cell"] not in leave_out
        ),
    )
    monkeypatch.setattr(sys, "argv", ["compare", str(folder), *flags])
    compare.main()
    return drawn


def test_a_contaminated_cell_is_marked_and_left_out_of_the_figure(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    clean = write_cell(raw / "clean")
    burst = write_cell(raw / "burst", burst_at=5.5)
    out = tmp_path / "out"
    collect([clean, burst], out)

    drawn = run_compare(monkeypatch, out)
    printed = capsys.readouterr().out
    assert "| clean |" in printed and "| contaminated |" in printed
    assert "contaminated: burst: 1 of 30 samples between requests over 10% (peak 60%)" in printed
    assert "left out of the figure" in printed
    assert drawn == ["clean"]

    assert run_compare(monkeypatch, out, "--keep-contaminated") == ["clean", "burst"]
    assert "drawn anyway" in capsys.readouterr().out
    assert results.load(out).skipped() == {}


def test_causes_column_lists_counts_in_cause_order():
    summary = {
        "deadline_misses": {
            "by_cause": {"overwritten": 2, "queued": 0, "slow_service": 6, "unknown": 1}
        }
    }
    assert compare.causes_cell(summary) == "2/0/6/1"
    assert compare.causes_cell({}) is None  # no deadlines, e.g. throughput mode


def test_an_interrupted_cell_is_marked_and_left_out_of_the_figure(tmp_path, monkeypatch, capsys):
    raw = tmp_path / "raw"
    raw.mkdir()
    full = write_cell(raw / "full", last_frame_fails=True)
    stopped = write_cell(raw / "stopped", aborted="KeyboardInterrupt()", last_frame_fails=True)
    out = tmp_path / "out"
    collect([full, stopped], out)
    misses = tmp_path / "misses"

    drawn = run_compare(monkeypatch, out, "--misses", str(misses))
    printed = capsys.readouterr().out
    full_row, stopped_row = (line for line in printed.splitlines() if line.startswith("| c |"))
    # The cell that ran to the end keeps its failed frame as a miss: 1 of 5 at D = T.
    assert full_row.endswith("| no |") and "| 0.2 |" in full_row
    assert stopped_row.endswith("| 5 of 10 sent |") and "| 0.0 |" in stopped_row
    assert (
        "interrupted: stopped: KeyboardInterrupt() after 5 of 10 frames; "
        "frames cut short, not counted as misses: 4; left out of the figure"
    ) in printed
    assert drawn == ["full"]
    assert (misses / "full.csv").read_text().count("\n") == 2  # header and frame 4
    assert (misses / "stopped.csv").read_text().count("\n") == 1  # header only


def test_compare_and_report_agree_on_gpu_load_for_control_cells(tmp_path):
    import json

    from harness import report
    from harness.records import read_records, write_records

    raw = tmp_path / "raw"
    raw.mkdir()
    cell = write_cell(raw / "ctrl", burst_at=2.5)
    # Mark frame 0 as the control bootstrap tick (control_tick == 0) and frames 1..3 as measured.
    # The burst at t=2.5 lies between tick 0 (ends at 1.0) and tick 1 (starts at 3.0), so
    # excluding control_tick == 0 leaves only gaps [5, 6) and [8, 9), which are clean.
    records = read_records(cell / "records.jsonl")
    for idx, rec in enumerate(records):
        rec.control_tick = idx
    write_records(cell / "records.jsonl", records)
    manifest = json.loads((cell / "manifest.json").read_text())
    manifest["control"] = {"hz": 30}
    manifest["control_ticks"] = []
    manifest["ticks_requested"] = 0
    (cell / "manifest.json").write_text(json.dumps(manifest))

    out = tmp_path / "out"
    collect([cell], out)
    loaded = results.load(out)
    raw_summary = report.report(cell)
    collected_summary = compare.cell_summary(loaded, loaded.cells[0])
    assert (
        collected_summary["gpu_load_between_requests"] == raw_summary["gpu_load_between_requests"]
    )
    assert collected_summary["gpu_load_between_requests"]["verdict"] == "clean"
