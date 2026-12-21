"""Run one model at several frame periods through the controller; show latency and clock by T.

    uv run python -m harness.sweep run configs/period_sweep.toml [--engine dummy] [--max-minutes N]
    uv run python -m harness.sweep show <sweep dir> [--figures DIR]

The frame period T is the time between frames. The GPU idles for T minus the
latency, so the sweep shows whether idle time between frames changes how long a
frame takes: the GPU clock governor lowers the clock while the GPU idles, and
`clock_mhz` in the report says what the clock was when each frame was sent.
A period shorter than the latency keeps the GPU busy back to back (the mailbox
overwrites the frames it cannot serve), which is the sweep's reference.

A sweep config is an ordinary controller config (configs/period_sweep.toml)
whose cells differ only in their period and frame count; `run` refuses any
other difference, so the sweep compares like with like. `run` makes
<runs_dir>/sweep-<config name>-<time>/ and runs every cell into it with
`harness.controller --runs-dir`, so each cell gets the controller's preflight,
manifest and raw logs, and a busy GPU skips a cell rather than stopping the
sweep. Then it shows the sweep.

`show` prints one row per cell, sorted by T, computed from the cells' raw logs
(harness.report), and with --figures draws sweep.png and .pdf into DIR. Nothing
is written into the sweep directory: it holds only the cell directories. To
keep a sweep, collect its cells into a results folder (harness.collect).
"""

import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; the Thor runs headless
import matplotlib.pyplot as plt

from harness import compare
from harness import config as config_module
from harness import paper_style as ps
from harness.report import report
from harness.serving import ENGINES
from harness.tables import markdown_table

# The only cell settings that may differ between the cells of a sweep.
VARIED = {"id", "cadence_s", "frames"}
EXIT_SKIPPED = 3  # harness.controller: finished, but skipped some cells

COLUMNS = [
    ("T s", lambda s: s["period_s"]),
    *compare.COLUMNS,
    ("GPU MHz during p50", lambda s: s.get("clock_mhz", {}).get("gpu_during", {}).get("p50")),
]


def check_sweep_config(config: config_module.Config) -> None:
    """Refuse a sweep whose cells differ in anything but id, period and frame count."""
    if len(config.cells) < 2:
        raise ValueError(f"{config.path}: a sweep needs at least two cells")
    first = asdict(config.cells[0])
    for cell in config.cells[1:]:
        differ = sorted(k for k, v in asdict(cell).items() if k not in VARIED and v != first[k])
        if differ:
            raise ValueError(
                f"{config.path}: cell {cell.id} differs from {config.cells[0].id} in {differ}; "
                f"a sweep's cells may differ only in {sorted(VARIED - {'id'})}"
            )
    periods = [cell.cadence_s for cell in config.cells]
    if len(set(periods)) != len(periods):
        raise ValueError(f"{config.path}: two cells have the same period: {periods}")


def controller_command(
    config_path: Path, sweep_dir: Path, engine: str | None, max_minutes: float | None
) -> list[str]:
    """The controller command line that runs every cell of the sweep into sweep_dir.

    With no `engine` the controller takes the config's [serving] selection.
    """
    command = [sys.executable, "-m", "harness.controller", str(config_path)]
    if engine is not None:
        command += ["--engine", engine]
    command += ["--runs-dir", str(sweep_dir)]
    if max_minutes is not None:
        command += ["--max-minutes", str(max_minutes)]
    return command


def run_sweep(config_path: Path, engine: str | None, max_minutes: float | None) -> Path:
    """Run every cell of the sweep config into a new sweep directory; return it."""
    config = config_module.load(config_path)
    check_sweep_config(config)
    sweep_dir = config.harness.runs_dir / f"sweep-{config_path.stem}-{datetime.now():%Y%m%d-%H%M%S}"
    sweep_dir.mkdir(parents=True)
    print(f"sweep directory: {sweep_dir}", flush=True)
    status = subprocess.run(controller_command(config_path, sweep_dir, engine, max_minutes))
    if status.returncode not in (0, EXIT_SKIPPED):  # a skipped cell is shown, not fatal
        raise SystemExit(f"the controller stopped with exit status {status.returncode}")
    return sweep_dir


def cell_dirs(sweep_dir: Path) -> list[Path]:
    return sorted(p for p in sweep_dir.iterdir() if (p / "manifest.json").exists())


def sweep_summaries(sweep_dir: Path) -> tuple[list[dict], dict[str, str]]:
    """One summary per measured cell, sorted by period, and the skipped cells with why."""
    summaries, skipped = [], {}
    for cell_dir in cell_dirs(sweep_dir):
        manifest = json.loads((cell_dir / "manifest.json").read_text())
        if manifest.get("skipped"):
            skipped[cell_dir.name] = manifest["skipped"]
            continue
        summary = report(cell_dir)
        summary["period_s"] = manifest["cadence_s"]
        summaries.append(summary)
    return sorted(summaries, key=lambda s: s["period_s"]), skipped


def plot_sweep(summaries: list[dict], title: str, path: Path) -> None:
    """Latency and GPU clock against the frame period, one point per cell."""
    ps.apply()
    measured = [s for s in summaries if "latency_ms" in s]
    periods = [s["period_s"] for s in measured]

    def clock(summary: dict, name: str) -> float | None:
        return summary.get("clock_mhz", {}).get(name, {}).get("p50")

    fig, (ax_latency, ax_clock) = plt.subplots(2, 1, figsize=(ps.COLUMN_IN, 3.6), sharex=True)
    for stat, style, colour in [("p50", "o-", ps.BLUE), ("p99", "s--", ps.ORANGE)]:
        latency = [s["latency_ms"][stat] for s in measured]
        ax_latency.plot(periods, latency, style, color=colour, ms=3, lw=1.1, label=stat)
    ax_latency.legend(loc="upper right")
    ax_latency.set_ylabel("latency (ms)")
    ax_latency.grid(axis="y")
    ps.panel_title(ax_latency, "a", f"served frames, {ps.TE} − {ps.TO}")

    if any(clock(s, "gpu_at_send") is not None for s in measured):
        for name, label, style, colour in [
            ("gpu_at_send", "at send", "o-", ps.BLUE),
            ("gpu_during", "during the frame", "s--", ps.ORANGE),
        ]:
            clocks = [clock(s, name) for s in measured]
            ax_clock.plot(periods, clocks, style, color=colour, ms=3, lw=1.1, label=label)
        ax_clock.legend(loc="lower right")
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
    ax_clock.set_ylabel("GPU clock, p50 (MHz)")
    ax_clock.set_xlabel("frame period $T$ (s)")
    ax_clock.set_xscale("log")
    ax_clock.grid(axis="y")
    ps.panel_title(ax_clock, "b", "GPU clock")
    fig.suptitle(title, fontsize=ps.F_SMALL)
    fig.tight_layout()
    ps.save(fig, path)


def show(sweep_dir: Path, figures_dir: Path | None) -> None:
    summaries, skipped = sweep_summaries(sweep_dir)
    print(markdown_table(summaries, COLUMNS))
    for cell, reason in skipped.items():
        print(f"skipped before its first frame: {cell} ({reason})")
    if figures_dir is not None and summaries:
        figures_dir.mkdir(parents=True, exist_ok=True)
        plot_sweep(summaries, sweep_dir.name, figures_dir / "sweep.png")
        print(f"figure: {figures_dir / 'sweep.png'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run", help="run every cell of a sweep config, then show it")
    run.add_argument("config", type=Path)
    run.add_argument(
        "--engine", choices=list(ENGINES), help="default: the config's [serving] engine"
    )
    run.add_argument("--max-minutes", type=float, help="passed to the controller")
    run.add_argument("--figures", type=Path, metavar="DIR", help="also draw the sweep here")
    shown = actions.add_parser("show", help="show a sweep from its cell directories")
    shown.add_argument("sweep_dir", type=Path)
    shown.add_argument("--figures", type=Path, metavar="DIR", help="also draw the sweep here")
    args = parser.parse_args()

    sweep_dir = args.sweep_dir if args.action == "show" else None
    if args.action == "run":
        sweep_dir = run_sweep(args.config, args.engine, args.max_minutes)
    show(sweep_dir, args.figures)


if __name__ == "__main__":
    main()
