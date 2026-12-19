"""Put the cells of a results folder on one axis.

    uv run python -m harness.compare results/<YYYY-MM-DD>-<question> [--misses DIR]

Prints a table with one row per cell and draws figures/miss_vs_deadline.png and
.pdf (one curve per cell, in the paper style of harness/paper_style.py). Every
number is computed here from the folder's raw tables (harness.report does the
arithmetic); the table is printed, not saved.

The "misses by cause" column counts missed frames by harness.report's
miss_cause, in the order overwritten/queued/slow_service/unknown. With
--misses DIR, each cell's per-miss table is written to DIR/<cell>.csv (never
into the results folder's raw tables).

The table's "GPU load" column is harness.report's check of the GPU load
between our requests: `clean`, `contaminated` (another job ran during the
cell) or `n/a`. A contaminated cell stays in the table but is left out of the
figure, and the leftover cells are printed; --keep-contaminated draws them too.
Cells skipped before their first frame are listed after the table.

The "interrupted" column says whether the operator stopped the cell (`aborted`
in its manifest): `no`, or how many of the requested frames were sent. An
interrupted cell stays in the table, with the frames the interrupt cut short
left out of its misses (harness.report's cut_short_by_interrupt), and is
always left out of the figure: its curve would stop partway through the run.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from harness import paper_style as ps
from harness import results
from harness.report import (
    CAUSES,
    DeviceTrace,
    busy_intervals,
    cell_metrics,
    interruption,
    load_between_requests,
    miss_rate_curve,
    miss_rows,
    scored_records,
    write_misses_csv,
)

LOAD_SHORT = {"clean": "clean", "contaminated": "contaminated", "not applicable": "n/a"}

COLUMNS = [
    ("cell", lambda s: s.get("cell_id") or s["run"]),
    ("frames", lambda s: s["n_requests"]),
    ("p50 ms", lambda s: s.get("latency_ms", {}).get("p50")),
    ("p99 ms", lambda s: s.get("latency_ms", {}).get("p99")),
    ("p99/p50", lambda s: s.get("latency_ms", {}).get("p99_over_p50")),
    ("timing", lambda s: s.get("timing")),
    ("complete", lambda s: s.get("complete")),
    ("miss @ D", lambda s: s.get("deadline_misses", {}).get("rate")),
    ("empty ticks", lambda s: s.get("control", {}).get("empty_ticks")),
    ("overwritten", lambda s: s["outcomes"]["overwritten"]),
    ("misses by cause", lambda s: causes_cell(s)),
    (
        "median service > D",
        lambda s: s.get("deadline_misses", {}).get("median_service_exceeds_budget"),
    ),
    ("wait max ms", lambda s: s.get("waiting_ms", {}).get("max")),
    ("prefill mean ms", lambda s: s.get("prefill_ms", {}).get("mean")),
    ("J/frame GPU", lambda s: s.get("energy_per_request_j", {}).get("gpu")),
    ("GPU MHz mean", lambda s: s.get("gpu_mhz", {}).get("mean")),
    ("GPU MHz at send p50", lambda s: s.get("clock_mhz", {}).get("gpu_at_send", {}).get("p50")),
    ("slowest 1% vs p50 ms", lambda s: s.get("tail_ms", {}).get("slowest_1pct_mean_minus_median")),
    ("tail stage", lambda s: largest_tail_stage(s)),
    ("GPU load", lambda s: LOAD_SHORT[s["gpu_load_between_requests"]["verdict"]]),
    ("interrupted", lambda s: interrupted_cell(s)),
]


def causes_cell(summary: dict) -> str | None:
    """Missed frames by cause as `overwritten/queued/slow_service/unknown` counts, e.g. 2/0/6/0."""
    by_cause = summary.get("deadline_misses", {}).get("by_cause")
    if by_cause is None:
        return None
    return "/".join(str(by_cause[cause]) for cause in CAUSES)


def interrupted_cell(summary: dict) -> str:
    """`no`, or `27 of 60 sent` for a cell the operator stopped."""
    interrupted = summary.get("interrupted")
    if interrupted is None:
        return "no"
    return f"{interrupted['frames_sent']} of {interrupted['frames_requested']} sent"


def largest_tail_stage(summary: dict) -> str | None:
    """The stage that grows most in the slowest 1% of served frames, with its delta in ms."""
    by_stage = {
        name: delta
        for name, delta in summary.get("tail_ms", {}).get("by_stage", {}).items()
        if delta is not None
    }
    if not by_stage:
        return None
    name = max(by_stage, key=by_stage.get)
    return f"{name} +{by_stage[name]:g}"


def summary_table(summaries: list[dict], columns: list = COLUMNS) -> str:
    """A Markdown table, one row per summary; `columns` are (header, getter) pairs."""
    header = "| " + " | ".join(name for name, _ in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    rows = ["| " + " | ".join(str(get(s)) for _, get in columns) + " |" for s in summaries]
    return "\n".join([header, rule, *rows]) + "\n"


def cut_short(loaded: results.Results, cell: str) -> list[int]:
    """The frames an interrupt cut short in this cell; empty if it ran to the end."""
    interrupted = interruption(loaded.manifest(cell), loaded.records(cell))
    return interrupted["cut_short_by_interrupt"] if interrupted else []


def cell_summary(loaded: results.Results, cell: dict) -> dict:
    records = loaded.records(cell["cell"])
    manifest = loaded.manifest(cell["cell"])
    summary = {"run": cell["cell"], "cell_id": cell["cell_id"]}
    interrupted = interruption(manifest, records)
    cut = []
    if interrupted is not None:
        summary["interrupted"] = interrupted
        cut = interrupted["cut_short_by_interrupt"]
    summary |= cell_metrics(manifest, records, DeviceTrace(loaded.power(cell["cell"])), cut)
    measured = [r for r in records if r.control_tick != 0]
    summary["gpu_load_between_requests"] = load_between_requests(
        manifest, measured, loaded.gpu_util(cell["cell"])
    )
    return summary


def write_cell_misses(loaded: results.Results, cell: str, path: Path) -> None:
    """One cell's per-miss table, with neighbour overlap from requests.csv's neighbour rows."""
    rows = miss_rows(
        scored_records(
            [r for r in loaded.records(cell) if r.control_tick != 0], cut_short(loaded, cell)
        ),
        DeviceTrace(loaded.power(cell)),
        loaded.gpu_util(cell),
        busy_intervals(loaded.neighbour_requests(cell)),
    )
    write_misses_csv(rows, path)


def is_alone(cell: dict) -> bool:
    return (cell.get("tenants") or 1) == 1 and (cell.get("load") or "none") == "none"


def plot_miss_rate_curves(
    loaded: results.Results, path: Path, leave_out: frozenset[str] = frozenset()
) -> None:
    """Share of frames that miss each deadline D, one line per cell, in the paper style.

    Blue and orange keep their one meaning: if the folder has exactly one cell
    running alone and the others have neighbours, alone is blue and the rest are
    orange. Otherwise (e.g. a sweep over T) every cell is black, told apart by its
    dash pattern. Each cell's frame period T is marked with a dotted line.
    Cells named in `leave_out` are not drawn.
    """
    ps.apply()
    curves = []
    longest = 0.0
    for cell in loaded.cells:
        records = [r for r in loaded.records(cell["cell"]) if r.control_tick != 0]
        if not records or cell["cell"] in leave_out:
            continue
        latencies = [r.latency_s for r in records if r.latency_s is not None]
        longest = max(longest, max(latencies, default=0.0), cell["cadence_s"] or 0.0)
        curves.append((cell, records))
    alone = [cell for cell, _ in curves if is_alone(cell)]
    colour_by_neighbours = len(alone) == 1 and len(curves) > 1

    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 2.4))
    dashes = iter(ps.DASHES * len(curves))
    for cell, records in curves:
        deadlines, rates = miss_rate_curve(records, longest * 1.5)
        if colour_by_neighbours and is_alone(cell):
            colour, style = ps.BLUE, "-"
        else:
            colour, style = (ps.ORANGE if colour_by_neighbours else ps.INK), next(dashes)
        ax.step(
            deadlines,
            100 * rates,
            where="post",
            color=colour,
            ls=style,
            lw=1.1,
            label=cell["cell_id"] or cell["cell"],
        )
    for period_s in sorted(
        {
            cell["cadence_s"]
            for cell, _ in curves
            if cell["cadence_s"] and not loaded.manifest(cell["cell"]).get("control")
        }
    ):
        ax.axvline(period_s, color=ps.INK, lw=ps.LW, ls=ps.DEADLINE_LS)
        ax.text(
            period_s,
            1.0,
            f" $T$ = {period_s:g} s",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=ps.F_SMALL,
            color=ps.INK,
        )
    ax.set_xlabel("deadline $D$ (s)")
    ax.set_ylabel("frames that miss $D$ (%)")
    ax.set_ylim(-2, 103)
    ax.grid(axis="y")
    fig.legend(
        loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=ps.F_SMALL, handlelength=2.6
    )
    rows = (len(curves) + 1) // 2
    printed = ps.footnote(fig, ps.D_MEANS, ps.T_MEANS)
    legend_in = 0.14 * rows
    notes_in = 0.11 * printed
    fig.set_figheight(2.2 + legend_in + notes_in)
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.5, notes_in / fig.get_figheight()))
    fig.tight_layout(rect=(0, (legend_in + notes_in + 0.05) / fig.get_figheight(), 1, 1))
    ps.save(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="a results folder written by harness.collect")
    parser.add_argument(
        "--misses",
        type=Path,
        metavar="DIR",
        help="also write each cell's per-miss table (harness.report.miss_rows) to DIR/<cell>.csv",
    )
    parser.add_argument(
        "--keep-contaminated",
        action="store_true",
        help="draw cells whose GPU load between requests was over the limit",
    )
    args = parser.parse_args()

    loaded = results.load(args.folder)
    summaries = [cell_summary(loaded, c) for c in loaded.cells]
    print(summary_table(summaries))
    for cell, reason in loaded.skipped().items():
        print(f"skipped before its first frame: {cell} ({reason})")
    contaminated = frozenset(
        s["run"] for s in summaries if s["gpu_load_between_requests"]["verdict"] == "contaminated"
    )
    for cell in sorted(contaminated):
        load = next(s for s in summaries if s["run"] == cell)["gpu_load_between_requests"]
        drawn = "drawn anyway" if args.keep_contaminated else "left out of the figure"
        print(
            f"contaminated: {cell}: {load['n_over_limit']} of {load['n_gap_samples']} samples "
            f"between requests over {load['limit_pct']:g}% (peak {load['peak_pct']:g}%), {drawn}"
        )
    interrupted = frozenset(s["run"] for s in summaries if "interrupted" in s)
    for cell in sorted(interrupted):
        stop = next(s for s in summaries if s["run"] == cell)["interrupted"]
        cut = ", ".join(str(i) for i in stop["cut_short_by_interrupt"]) or "none"
        print(
            f"interrupted: {cell}: {stop['aborted']} after {stop['frames_sent']} of "
            f"{stop['frames_requested']} frames; frames cut short, not counted as misses: "
            f"{cut}; left out of the figure"
        )
    if args.misses is not None:
        for cell in loaded.cells:
            write_cell_misses(loaded, cell["cell"], args.misses / f"{cell['cell']}.csv")
    figures = args.folder / results.FIGURES
    figures.mkdir(exist_ok=True)
    incomplete = frozenset(s["run"] for s in summaries if s.get("complete") is False)
    leave_out = incomplete | interrupted | (frozenset() if args.keep_contaminated else contaminated)
    plot_miss_rate_curves(loaded, figures / "miss_vs_deadline.png", leave_out)
    print(f"figure: {figures / 'miss_vs_deadline.png'}")


if __name__ == "__main__":
    main()
