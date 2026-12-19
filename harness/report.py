"""Statistics and plots of one cell, computed from its raw logs and never stored with them.

    uv run python -m harness.report /data/projects/rohan/runs/<cell> [--figures DIR] [--misses CSV]

Reads records.jsonl, power.csv and manifest.json (or run.json from the older
runner) and prints the summary. With --figures, also draws latency_cdf.png,
miss_vs_deadline.png and timeline.png (each also as .pdf, in the paper style of
harness/paper_style.py) into DIR. With --misses, also writes the per-miss table
(`miss_rows`: one row per missed frame, its cause and the evidence) to CSV.
Nothing is written into the cell directory: it holds only what was measured.

The arithmetic is in harness/analysis.py, shared with harness/compare.py and
harness/partition.py, so a cell reads the same here and in a results folder.
This module only reads the cell, and draws and writes what it is asked for.

Use each recorded deadline for scoring. Mailbox cells default to D = T.
Control refills use the last covered dispatch. An overwritten frame or a
request with no usable response misses every deadline.

Besides latency percentiles, the summary says where the time goes. These use
served frames only, since an overwritten frame was never sent:
- `stages_ms`: each served frame split into consecutive stages that add up to
  its latency (the function `stages_ms` does one frame).
- `tail_ms`: the slowest 1% of served frames against the median, stage by
  stage, so the largest delta names the stage the tail comes from.
- `clock_mhz`: the GPU and memory clocks when frames were sent and while they
  ran, matched to each frame by the sampler's timestamps (`request_clocks_mhz`).
`breakdown` gives one frame's stages and clocks as one flat row.

Each missed frame gets one cause (`miss_cause`: overwritten, queued,
slow_service or unknown); `deadline_misses.by_cause` counts them, and the
counts add up to `deadline_misses.missed`. `deadline_misses.
median_service_exceeds_budget` says whether a typical frame could meet D = T at
all. The per-miss table reads the neighbours' own request logs
(background-N.jsonl) for the time each missed frame overlapped them.

A cell the operator stopped (Ctrl-C) has `aborted` in its manifest, and its
summary has `interrupted` near the top: why it stopped, how many of the requested
frames were sent, and the frames the interrupt cut short (`cut_short_by_interrupt`).
Those frames stay in the records and in `outcomes`, but they are not deadline
misses: they are left out of `deadline_misses`, the miss rate and the per-miss
table, and `deadline_misses.cut_short_by_interrupt` counts them.
Every cell also has a `stop_reason`: `completed`, `max_minutes` (the run's time
limit ended it before all its frames were sent) or `aborted`.

GPU load during the run is checked here too, against the preflight limit in the
manifest (harness/preflight.py). gpu_util.csv holds total load, so only the gaps
between our own requests say anything about other jobs: a gap runs from one
record's last token to the next record's send. nvidia-smi holds each load value
for a while, so our own request still shows after its last token: on the Thor
(2026-11-30, 16 gaps in results/2026-11-30-preflight-and-partition-checks) the
first quiet sample came 0.10 to 0.49 s after it. Samples within GAP_GUARD_S of a
request's end are skipped.
A cell with other tenants or a co-runner gets `not applicable`: those
neighbours are ours, and total load cannot tell them from a labmate's job.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; the Thor runs headless
import matplotlib.pyplot as plt
import numpy as np

from harness import paper_style as ps
from harness.analysis import (
    MISS_COLUMNS,
    CellData,
    DeviceTrace,
    analyze_cell,
    answered_records,
    miss_rate_curve,
    miss_rows,
)
from harness.records import RequestRecord


def write_misses_csv(rows: list[dict], path: Path) -> None:
    """The per-miss table. Derived, so it goes where the user asks, never into a cell."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MISS_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if v is None else v for k, v in row.items()})


def mark_deadline(ax, period_s: float | None, vertical: bool = True) -> None:
    """The cell's deadline D = T, dotted black, labelled at the axis edge."""
    if period_s is None:
        return
    if vertical:
        ax.axvline(period_s, color=ps.INK, lw=ps.LW, ls=ps.DEADLINE_LS)
        ax.text(
            period_s,
            1.0,
            f" $D$ = {period_s:g} s",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=ps.F_SMALL,
            color=ps.INK,
        )
    else:
        ax.axhline(period_s, color=ps.INK, lw=ps.LW, ls=ps.DEADLINE_LS)
        ax.text(
            0.0,
            period_s,
            f" $D$ = {period_s:g} s",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=ps.F_SMALL,
            color=ps.INK,
        )


def definitions(period_s: float | None) -> tuple[str, ...]:
    """What D and T mean, for the figures that show them."""
    return (ps.D_MEANS, ps.T_MEANS) if period_s is not None else ()


def plot_latency_cdf(records: list[RequestRecord], period_s: float | None, path: Path) -> None:
    """Share of all frames finished by each latency, with the deadline marked if there is one.

    Overwritten and failed frames never finish, so the curve stops below 100 %.
    """
    latencies = np.sort([r.latency_s for r in answered_records(records)])
    share_finished = 100 * np.arange(1, len(latencies) + 1) / len(records)
    notes = definitions(period_s)

    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 2.0 + 0.2 * len(notes)))
    ax.step(latencies, share_finished, where="post", color=ps.BLUE, lw=1.1)
    mark_deadline(ax, period_s)
    ax.set_xlabel(f"latency, {ps.TE} − {ps.TO} (s)")
    ax.set_ylabel("frames finished (%)")
    ax.set_ylim(0, 103)
    ax.grid(axis="y")
    printed = ps.footnote(fig, *notes) if notes else 0
    fig.set_figheight(2.0 + 0.11 * printed)
    fig.tight_layout(rect=(0, 0.11 * printed / fig.get_figheight(), 1, 1))
    ps.save(fig, path)


def plot_miss_rate_vs_deadline(
    records: list[RequestRecord], period_s: float | None, path: Path
) -> None:
    """Share of frames (overwritten and failed included) that miss each deadline D."""
    latencies = [r.latency_s for r in answered_records(records)]
    longest = max(latencies, default=1.0)
    max_deadline = max(longest * 1.5, (period_s or 0) * 1.5)
    deadlines, rates = miss_rate_curve(records, max_deadline)
    notes = definitions(period_s) or (ps.D_MEANS,)

    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 2.0 + 0.2 * len(notes)))
    ax.step(deadlines, 100 * rates, where="post", color=ps.BLUE, lw=1.1)
    mark_deadline(ax, period_s)
    ax.set_xlabel("deadline $D$ (s)")
    ax.set_ylabel("frames that miss $D$ (%)")
    ax.set_ylim(-2, 103)
    ax.grid(axis="y")
    printed = ps.footnote(fig, *notes)
    fig.set_figheight(2.0 + 0.11 * printed)
    fig.tight_layout(rect=(0, 0.11 * printed / fig.get_figheight(), 1, 1))
    ps.save(fig, path)


def plot_timeline(
    records: list[RequestRecord],
    device: DeviceTrace,
    gpu_util: list[tuple[float, float]],
    period_s: float | None,
    path: Path,
) -> None:
    """Per-frame latency over the cell, with GPU clock and GPU load in panels beneath it.

    A slow frame can be matched by eye to a clock drop or a load spike. Frames
    later than D = T are orange; overwritten or failed frames are marked at the
    bottom of panel (a).
    """
    t0 = min(r.t_origin for r in records)
    notes = definitions(period_s)
    fig, (ax_lat, ax_clock, ax_load) = plt.subplots(
        3,
        1,
        figsize=(ps.WIDTH_IN, 3.6 + 0.15 * len(notes)),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1, 1]},
    )

    ok = answered_records(records)
    late = [r for r in ok if r.missed]
    on_time = [r for r in ok if r not in late]
    ax_lat.scatter(
        [r.t_origin - t0 for r in on_time],
        [r.latency_s for r in on_time],
        s=7,
        color=ps.BLUE,
        lw=0,
        label="frame, on time",
        zorder=3,
    )
    if late:
        ax_lat.scatter(
            [r.t_origin - t0 for r in late],
            [r.latency_s for r in late],
            s=7,
            color=ps.ORANGE,
            lw=0,
            label="frame, late",
            zorder=3,
        )
    dropped = [r for r in records if r.outcome != "ok"]
    if dropped:
        ax_lat.scatter(
            [r.t_origin - t0 for r in dropped],
            [0] * len(dropped),
            s=12,
            marker="x",
            color=ps.ORANGE,
            lw=0.8,
            label="overwritten or failed",
            zorder=3,
        )
    mark_deadline(ax_lat, period_s, vertical=False)
    tallest = max([r.latency_s for r in ok] + [period_s or 0.0])
    ax_lat.set_ylim(0, 1.18 * tallest)  # room above the deadline for its label
    ax_lat.set_ylabel("latency (s)")
    ax_lat.grid(axis="y")
    ax_lat.legend(loc="upper right", ncol=3, handletextpad=0.3)
    ps.panel_title(ax_lat, "a", f"every frame, {ps.TE} − {ps.TO}")

    if "gpu" in device.clocks_mhz:
        ax_clock.plot(device.t - t0, device.clocks_mhz["gpu"], color=ps.INK, lw=0.6)
    else:
        ax_clock.text(
            0.5,
            0.5,
            "no GPU clock samples",
            ha="center",
            va="center",
            transform=ax_clock.transAxes,
            color=ps.MUTED,
        )
    ax_clock.set_ylabel("MHz")
    ax_clock.grid(axis="y")
    ps.panel_title(ax_clock, "b", "GPU clock")

    if gpu_util:
        ax_load.plot(
            [t - t0 for t, _ in gpu_util], [u for _, u in gpu_util], color=ps.MUTED, lw=0.6
        )
        ax_load.set_ylim(0, 103)
    else:
        ax_load.text(
            0.5,
            0.5,
            "no GPU load samples",
            ha="center",
            va="center",
            transform=ax_load.transAxes,
            color=ps.MUTED,
        )
    ax_load.set_ylabel("%")
    ax_load.grid(axis="y")
    ps.panel_title(ax_load, "c", "GPU load, all processes")
    ax_load.set_xlabel("time since the first frame (s)")
    printed = ps.footnote(fig, *notes) if notes else 0
    fig.set_figheight(3.6 + 0.11 * printed)
    fig.tight_layout(rect=(0, 0.11 * printed / fig.get_figheight(), 1, 1), h_pad=0.4)
    ps.save(fig, path)


def report(run_dir: Path, figures_dir: Path | None = None, misses_csv: Path | None = None) -> dict:
    """Summarize a directory and return the summary.

    Draws the plots into figures_dir and writes the per-miss table to misses_csv
    when given.
    """
    cell = CellData.from_dir(run_dir)
    summary = analyze_cell(cell)
    manifest = cell.manifest
    period_s = (
        None if "control" in manifest else manifest.get("deadline_s") or manifest.get("period_s")
    )

    if misses_csv is not None:
        write_misses_csv(
            miss_rows(cell.scored, cell.device, cell.gpu_util, cell.neighbours), misses_csv
        )
    if figures_dir is not None and answered_records(cell.measured):
        figures_dir.mkdir(parents=True, exist_ok=True)
        ps.apply()
        plot_latency_cdf(cell.scored, period_s, figures_dir / "latency_cdf.png")
        plot_miss_rate_vs_deadline(cell.scored, period_s, figures_dir / "miss_vs_deadline.png")
        plot_timeline(
            cell.measured, cell.device, cell.gpu_util, period_s, figures_dir / "timeline.png"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--figures", type=Path, metavar="DIR", help="also draw the plots here")
    parser.add_argument(
        "--misses", type=Path, metavar="CSV", help="also write one row per missed frame here"
    )
    args = parser.parse_args()
    print(json.dumps(report(args.run_dir, args.figures, args.misses), indent=2))


if __name__ == "__main__":
    main()
