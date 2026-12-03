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
