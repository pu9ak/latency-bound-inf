"""GPU partition size and frame time (S4, #14): the tables and figures of one results folder.

    uv run python -m harness.partition results/<YYYY-MM-DD>-<question> [--deadline S ...]
        [--predictions CSV] [--init-predictions] [--frames DIR] [--asked-sms 20,10,6,4]

Every number is computed here from the folder's raw tables; the tables are
printed, not saved. Figures go to the folder's figures/.

Tables, in this order:
1. Cells: verified SM count of tenant 0, frame time and engine time
   (p50, p99, max), and the GPU clock at send and during service.
   Then the fit t(n) = a + b / n of frame and engine p50 against SMs over the
   one-tenant cells, its residuals, and with --admit D the fewest SMs that
   meet D: n >= b / (D - a).
2. Prediction error: measured minus predicted, in ms, for frame time and
   engine time, per one-tenant cell, read from the predictions file
   (default <folder>/predictions.csv). Positive means slower than predicted.
   Then the spread of each statistic across repeats of the same cell.
3. Deadline check: tenant 0's misses at each deadline D, and its frame-time
   difference from the time-sliced cell with the same tenants and load.

Figures:
- sm_curve.png: frame time and engine time against verified SM count, with the
  inverse-SM curve from the full-device reference (the one-tenant cell without
  MPS). SM counts that #14 asks for but no cell ran are marked unavailable.
- sharing_misses.png: share of frames that miss each deadline, for the cells
  with neighbours and the full-device reference.
- clocks.png: each frame's GPU clock at send and during service, and how long
  the clock took to climb after the send. The clock is not pinned on the Thor
  (no sudo), so a frame sent after an idle gap starts at the governor floor.

Definitions:
- frame time: release (t_origin) to completion (t_done), matching
  harness.report (t_scheduled to t_usable for new runs; t_arrival to
  t_last_token for historical logs). Engine time: llama-server's own
  prompt + decode time. A frame with no answer has neither.
- verified SMs: for an MPS partition, the size MPS reported for tenant 0's
  partition (manifest `tenancy.sms_verified[0]`). For a cell without MPS, the
  whole GPU: `tenancy.gpu_sms` of a partitioned cell in the same folder with the
  same power-gating mask (`device.gpu_pg_mask`), since a cell without MPS does
  not read the SM count itself. Blank if there is none.
- clock ramp: time from the send to the first GPU clock reading at or above
  the median clock of that frame's service.
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from harness import paper_style as ps
from harness import results
from harness.records import RequestRecord
from harness.report import DeviceTrace, cut_short_by_interrupt, miss_rate_curve, stages_ms

ASKED_SMS = (20, 10, 6, 4)  # #14 step 6

# The predictions file. Pulak fills it in before the independent repeats run
# (#14 step 5); this module only reads it. Columns as in #14's table, plus the
# date the prediction was written, so a repeat run before it can be flagged.
PREDICTION_COLUMNS = [
    "verified_sms",
    "reference_run",
    "statistic",  # p50, p99, mean, max or min of the cell's frames
    "predicted_frame_ms",
    "predicted_engine_ms",
    "reason",
    "written_on",  # YYYY-MM-DD
]
STATISTICS = {
    "p50": lambda v: float(np.percentile(v, 50)),
    "median": lambda v: float(np.percentile(v, 50)),
    "p99": lambda v: float(np.percentile(v, 99)),
    "mean": lambda v: float(np.mean(v)),
    "max": lambda v: float(np.max(v)),
    "min": lambda v: float(np.min(v)),
}

FRAME_COLUMNS = [
    "req_id",
    "outcome",
    "frame_ms",
    "wait_ms",
    "service_ms",
    "engine_ms",
    "outside_engine_ms",
    "gpu_at_send_mhz",
    "gpu_during_mhz",
    "gpu_min_during_mhz",
    "gpu_ramp_ms",
    "memory_at_send_mhz",
    "memory_during_mhz",
]


def r1(value: float | None) -> float | None:
    """One decimal; None for a missing or NaN value."""
    if value is None or np.isnan(value):
        return None
    return round(float(value), 1)


def frame_row(record: RequestRecord, device: DeviceTrace) -> dict:
    """One frame of tenant 0: its times (ms) and clocks (MHz). Blank where it had no answer."""
    row = {"req_id": record.req_id, "outcome": record.outcome}
    if record.t_done is None or record.t_send is None:
        return row
    t_send, t_done = record.t_send, record.t_done
    stages = stages_ms(record)
    row |= {
        "frame_ms": record.latency_s * 1000,
        "wait_ms": r1(stages["wait"]),
        "service_ms": r1((t_done - t_send) * 1000),
        "engine_ms": r1(record.engine_total_ms),
    }
    if record.engine_total_ms is not None:
        row["outside_engine_ms"] = r1(stages["outside_engine"])
    if "gpu" in device.clocks_mhz:
        during = device.median_clock("gpu", t_send, t_done)
        in_service = device.clock_readings("gpu", t_send, t_done)
        row |= {
            "gpu_at_send_mhz": r1(device.clock_at("gpu", t_send)),
            "gpu_during_mhz": r1(during),
            "gpu_min_during_mhz": r1(in_service.min()) if len(in_service) else None,
            "gpu_ramp_ms": r1(device.time_to_reach("gpu", t_send, t_done, during) * 1000),
        }
    if "memory" in device.clocks_mhz:
        row |= {
            "memory_at_send_mhz": r1(device.clock_at("memory", t_send)),
            "memory_during_mhz": r1(device.median_clock("memory", t_send, t_done)),
        }
    return row


def frame_rows(loaded: results.Results, cell: str) -> list[dict]:
    device = DeviceTrace(loaded.power(cell))
    return [frame_row(r, device) for r in loaded.records(cell)]


def values(rows: list[dict], key: str) -> list[float]:
    return [row[key] for row in rows if row.get(key) is not None]


def stat(rows: list[dict], key: str, name: str) -> float | None:
    """A statistic (STATISTICS) of one column over the frames that have it."""
    found = values(rows, key)
    return r1(STATISTICS[name](found)) if found else None


# ---- SM counts ----


def pg_mask(manifest: dict) -> str | None:
    mask = manifest.get("device", {}).get("gpu_pg_mask")
    return mask.strip() if mask else None


def whole_gpu_sms(manifests: dict[str, dict]) -> dict[str, int]:
    """The GPU's SM count by power-gating mask, from the partitioned cells that read it."""
    found: dict[str, set[int]] = {}
    for manifest in manifests.values():
        gpu_sms = manifest.get("tenancy", {}).get("gpu_sms")
        if gpu_sms is not None and pg_mask(manifest) is not None:
            found.setdefault(pg_mask(manifest), set()).add(gpu_sms)
    for mask, counts in found.items():
        if len(counts) > 1:
            raise ValueError(f"power-gating mask {mask}: cells read different SM counts {counts}")
    return {mask: counts.pop() for mask, counts in found.items()}


def verified_sms(manifest: dict, by_mask: dict[str, int]) -> tuple[int | None, str]:
    """Tenant 0's SM count and where it comes from (see the module docstring)."""
    tenancy = manifest.get("tenancy", {})
    if tenancy.get("sharing") == "mps-partitioned":
        verified = tenancy.get("sms_verified")
        if not verified:
            return None, "partition not verified"
        return verified[0], "MPS partition"
    if tenancy.get("gpu_sms") is not None:
        return tenancy["gpu_sms"], "whole GPU"
    if pg_mask(manifest) in by_mask:
        return by_mask[pg_mask(manifest)], "whole GPU (SM count from same-mask cells)"
    return None, "whole GPU, SM count unknown"


# ---- table 1: cells ----


def describe(cell: dict, manifest: dict) -> str:
    """Sharing and load in a few words, e.g. `3 tenants, MPS [6, 4, 2] SMs, saturating`."""
    tenants = cell.get("tenants") or 1
    tenancy = manifest.get("tenancy", {})
    if cell.get("sharing") == "mps-partitioned":
        split = tenancy.get("sms_verified") or tenancy.get("sms_requested")
        sharing = f"MPS {split[0] if split and len(split) == 1 else split} SMs"
    else:
        sharing = "time-sliced" if tenants > 1 else "no MPS"
    interrupted = ", interrupted" if cell.get("aborted") else ""
    if tenants == 1:
        return f"1 tenant, {sharing}{interrupted}"
    return f"{tenants} tenants, {sharing}, {cell.get('load')}{interrupted}"


def cell_rows(loaded: results.Results) -> tuple[list[dict], dict[str, list[dict]]]:
    """One summary row per cell, and every cell's per-frame rows."""
    manifests = {c["cell"]: loaded.manifest(c["cell"]) for c in loaded.cells}
    by_mask = whole_gpu_sms(manifests)
    rows, frames = [], {}
    for cell in sorted(loaded.cells, key=lambda c: c["wall_start"] or ""):  # in run order
        name = cell["cell"]
        manifest = manifests[name]
        if "control" in manifest:
            raise ValueError("use harness.compare for dynamic refill deadlines")
        frames[name] = frame_rows(loaded, name)
        cut_short = cut_short_by_interrupt(manifest, loaded.records(name))
        sms, source = verified_sms(manifest, by_mask)
        f = frames[name]
        rows.append(
            {
                "cell": name,
                "cell_id": cell["cell_id"],
                "setting": describe(cell, manifest),
                "tenants": cell.get("tenants") or 1,
                "load": cell.get("load") or "none",
                "sharing": cell.get("sharing") or "timeslice",
                "period_s": cell["cadence_s"],
                "time_origin": manifest.get("timing", "arrival"),
                "budget_s": manifest.get("deadline_s"),
                "sms": sms,
                "sms_source": source,
                "pg_mask": pg_mask(manifest),
                "wall_start": cell["wall_start"],
                "interrupted": bool(manifest.get("aborted")),
                "cut_short": len(cut_short),
                "scheduled": scheduled_count(cell, f, cut_short),
                "answered": len(values(f, "frame_ms")),
                "frame_p50": stat(f, "frame_ms", "p50"),
                "frame_p99": stat(f, "frame_ms", "p99"),
                "frame_max": stat(f, "frame_ms", "max"),
                "engine_p50": stat(f, "engine_ms", "p50"),
                "engine_p99": stat(f, "engine_ms", "p99"),
                "outside_p50": stat(f, "outside_engine_ms", "p50"),
                "gpu_send_p50": stat(f, "gpu_at_send_mhz", "p50"),
                "gpu_send_max": stat(f, "gpu_at_send_mhz", "max"),
                "gpu_during_p50": stat(f, "gpu_during_mhz", "p50"),
                "gpu_min_during": stat(f, "gpu_min_during_mhz", "min"),
                "ramp_p50": stat(f, "gpu_ramp_ms", "p50"),
                "ramp_max": stat(f, "gpu_ramp_ms", "max"),
                "memory_during_p50": stat(f, "memory_during_mhz", "p50"),
            }
        )
    add_inverse_sm(rows)
    return rows, frames


def add_inverse_sm(rows: list[dict]) -> None:
    """Each cell's frame and engine p50 if they scaled as 1 / SMs from the full-device reference."""
    reference = full_device_reference(rows)
    for r in rows:
        for key in ("frame_p50", "engine_p50"):
            known = reference and reference[key] is not None and r["sms"]
            r[f"inverse_sm_{key}"] = (
                r1(inverse_sm_ms(reference[key], reference["sms"], r["sms"])) if known else None
            )


def scheduled_count(cell: dict, frames: list[dict], cut_short: list[int]) -> int:
    """Frames that count for deadlines.

    In a cell that ran to the end: every frame it was set to send, so a frame
    never emitted counts too. In an interrupted cell (as in harness.report): the
    frames it sent, less those the interrupt cut short.
    """
    if cell.get("aborted"):
        return len(frames) - len(cut_short)
    return max(cell.get("frames_requested") or 0, len(frames))


CELL_TABLE = [
    ("cell", "cell_id"),
    ("setting", "setting"),
    ("SMs", "sms"),
    ("SMs from", "sms_source"),
    ("answered / scheduled", lambda r: f"{r['answered']} / {r['scheduled']}"),
    ("frame p50 ms", "frame_p50"),
    ("frame p99 ms", "frame_p99"),
    ("frame max ms", "frame_max"),
    ("engine p50 ms", "engine_p50"),
    ("engine p99 ms", "engine_p99"),
    ("1/SM frame p50 ms", "inverse_sm_frame_p50"),
    ("1/SM engine p50 ms", "inverse_sm_engine_p50"),
    ("outside engine p50 ms", "outside_p50"),
    ("GPU MHz at send p50 (max)", lambda r: f"{r['gpu_send_p50']} ({r['gpu_send_max']})"),
    ("GPU MHz during p50 (min)", lambda r: f"{r['gpu_during_p50']} ({r['gpu_min_during']})"),
    ("clock ramp p50 (max) ms", lambda r: f"{r['ramp_p50']} ({r['ramp_max']})"),
    ("memory MHz during p50", "memory_during_p50"),
]


def markdown(rows: list[dict], columns: list[tuple]) -> str:
    """A Markdown table; each column is (header, key or getter). None prints as blank."""

    def text(row, get):
        value = get(row) if callable(get) else row.get(get)
        return "" if value is None else str(value)

    header = "| " + " | ".join(name for name, _ in columns) + " |"
    rule = "|" + "|".join("---" for _ in columns) + "|"
    body = ["| " + " | ".join(text(row, get) for _, get in columns) + " |" for row in rows]
    return "\n".join([header, rule, *body]) + "\n"


# ---- reference curve ----


def full_device_reference(rows: list[dict]) -> dict | None:
    """The one-tenant cell without MPS whose SM count is known: the inverse-SM reference.

    If the folder holds repeats of it, the first (by start time) is the reference.
    """
    found = [
        r
        for r in rows
        if r["tenants"] == 1 and r["sharing"] == "timeslice" and r["sms"] is not None
    ]
    return min(found, key=lambda r: r["wall_start"] or "") if found else None


def inverse_sm_ms(reference_ms: float, reference_sms: int, sms: float) -> float:
    """Time on `sms` SMs if it scaled as 1 / SM count from the reference."""
    return reference_ms * reference_sms / sms


def plot_sm_curve(rows: list[dict], frames: dict[str, list[dict]], asked: tuple, path: Path):
    """Frame time (a) and engine time (b) against verified SMs, one-tenant cells only."""
    ps.apply()
    one_tenant = [r for r in rows if r["tenants"] == 1 and r["sms"] is not None]
    reference = full_device_reference(rows)
    measured_sms = sorted({r["sms"] for r in one_tenant})
    x_max = max([*measured_sms, *asked], default=1)
    fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH_IN, 2.6))
    for ax, key, letter, label in [
        (axes[0], "frame_ms", "a", "frame time"),
        (axes[1], "engine_ms", "b", "engine time"),
    ]:
        for r in one_tenant:
            # Spread a cell's frames a little sideways; the reference and the partition
            # of the whole GPU share an SM count, so they sit either side of it.
            offset = -0.15 if r["sharing"] == "timeslice" else 0.15
            colour = ps.BLUE if r is reference else ps.INK
            ys = values(frames[r["cell"]], key)
            ax.scatter(np.full(len(ys), r["sms"] + offset), ys, s=4, color=colour, alpha=0.4, lw=0)
            if ys:
                ax.plot(r["sms"] + offset, np.median(ys), marker="_", ms=9, color=colour, mew=1.2)
        ref_ms = reference and stat(frames[reference["cell"]], key, "p50")
        if ref_ms:
            grid = np.linspace(min([*measured_sms, *asked]) * 0.9, x_max * 1.05, 200)
            ax.plot(
                grid,
                inverse_sm_ms(ref_ms, reference["sms"], grid),
                color=ps.BLUE,
                ls=ps.DASHES[0],
                lw=ps.LW,
                label=f"p50 at {reference['sms']} SMs $\\times$ {reference['sms']} / SMs",
            )
        else:
            ax.text(
                0.5,
                0.95,
                "full-device reference: unavailable",
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=ps.F_SMALL,
                color=ps.MUTED,
            )
        for sms in asked:
            if sms not in measured_sms:
                ax.axvline(sms, color=ps.CONTEXT, lw=ps.LW, ls=ps.DEADLINE_LS)
                ax.text(
                    sms,
                    0.5,
                    f" {sms} SMs: unavailable",
                    transform=ax.get_xaxis_transform(),
                    rotation=90,
                    ha="right",
                    va="center",
                    fontsize=ps.F_SMALL,
                    color=ps.MUTED,
                )
        ax.set_xticks(sorted({*measured_sms, *asked}))
        ax.set_xlim(0, x_max + 1.5)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("verified SMs of tenant 0")
        ax.set_ylabel(f"{label} (ms)")
        ax.grid(axis="y")
        ps.panel_title(ax, letter, label)
    if axes[0].get_legend_handles_labels()[0]:
        axes[0].legend(loc="upper right", fontsize=ps.F_SMALL)
    printed = ps.footnote(
        fig,
        "Dots: frames; bars: median. Blue: full-device reference (one tenant, no MPS); "
        "black: MPS partitions, drawn right of the reference where they share an SM count.",
    )
    fig.tight_layout(rect=(0, (0.05 + 0.11 * printed) / fig.get_figheight(), 1, 1))
    ps.save(fig, path)


# ---- SM-count fit ----


def fit_inverse_sm(points: list[tuple[int, float]]) -> dict | None:
    """Least-squares fit of t(n) = a + b / n to (SMs, ms) points, with standard errors.

    One point per cell (its median), so the errors reflect how far the cells sit
    from the curve, not the small frame-to-frame spread inside a cell. Needs two
    distinct SM counts; the standard errors need more points than parameters.
    """
    if len({n for n, _ in points}) < 2:
        return None
    x = np.array([1 / n for n, _ in points])
    y = np.array([t for _, t in points])
    design = np.column_stack([np.ones_like(x), x])
    (a, b), *_ = np.linalg.lstsq(design, y, rcond=None)
    residuals = y - (a + b * x)
    dof = len(points) - 2
    se_a = se_b = None
    if dof > 0:
        covariance = (residuals @ residuals / dof) * np.linalg.inv(design.T @ design)
        se_a, se_b = (float(np.sqrt(v)) for v in np.diag(covariance))
    return {
        "a_ms": float(a),
        "b_sm_ms": float(b),
        "se_a_ms": se_a,
        "se_b_sm_ms": se_b,
        "dof": dof,
        "residuals_ms": [float(r) for r in residuals],
    }


def admission_sms(a_ms: float, b_sm_ms: float, deadline_ms: float) -> float | None:
    """Fewest SMs that meet the deadline under t(n) = a + b / n: n >= b / (D - a).

    None if D <= a: no number of SMs meets it.
    """
    return b_sm_ms / (deadline_ms - a_ms) if deadline_ms > a_ms else None


def round_up(n: float | None, step: int) -> int | None:
    """n rounded up to a whole multiple of `step` (MPS gives SMs in chunks)."""
    return None if n is None else int(step * np.ceil(n / step - 1e-9))


def fit_rows(rows: list[dict]) -> tuple[dict, list[dict]]:
    """Fits of frame and engine p50 to a + b / n over one-tenant cells, and the residuals."""
    one_tenant = [r for r in rows if r["tenants"] == 1 and r["sms"] is not None]
    fits = {}
    for key in ("frame_p50", "engine_p50"):
        points = [(r["sms"], r[key]) for r in one_tenant if r[key] is not None]
        fits[key] = fit_inverse_sm(points)
    residuals = []
    for r in one_tenant:
        row = {"cell": r["cell_id"], "sms": r["sms"]}
        for key, fit in fits.items():
            if fit is not None and r[key] is not None:
                fitted = fit["a_ms"] + fit["b_sm_ms"] / r["sms"]
                row[key] = r[key]
                row[f"{key}_fitted"] = r1(fitted)
                row[f"{key}_residual"] = r1(r[key] - fitted)
        residuals.append(row)
    return fits, residuals


FIT_RESIDUAL_TABLE = [
    ("cell", "cell"),
    ("SMs", "sms"),
    ("frame p50 ms", "frame_p50"),
    ("fitted", "frame_p50_fitted"),
    ("residual ms", "frame_p50_residual"),
    ("engine p50 ms", "engine_p50"),
    ("fitted", "engine_p50_fitted"),
    ("residual ms", "engine_p50_residual"),
]


def describe_fit(name: str, fit: dict | None) -> str:
    if fit is None:
        return f"{name}: no fit (fewer than two SM counts)"
    se = (
        f" ± {fit['se_a_ms']:.1f}" if fit["se_a_ms"] is not None else "",
        f" ± {fit['se_b_sm_ms']:.0f}" if fit["se_b_sm_ms"] is not None else "",
    )
    return (
        f"{name}: a = {fit['a_ms']:.1f}{se[0]} ms, b = {fit['b_sm_ms']:.0f}{se[1]} SM·ms "
        f"(± one standard error, {fit['dof']} degrees of freedom)"
    )


def admission_rows(fit: dict, deadlines_s: list[float], chunk: int) -> list[dict]:
    """Fewest SMs per deadline, at the fitted a and b and at both raised by two standard errors."""
    out = []
    for deadline_s in deadlines_s:
        n = admission_sms(fit["a_ms"], fit["b_sm_ms"], deadline_s * 1000)
        row = {"deadline_s": deadline_s, "n": r1(n) if n else None, "chunks": round_up(n, chunk)}
        if fit["se_a_ms"] is not None:
            slow = admission_sms(
                fit["a_ms"] + 2 * fit["se_a_ms"],
                fit["b_sm_ms"] + 2 * fit["se_b_sm_ms"],
                deadline_s * 1000,
            )
            row |= {"n_slow": r1(slow) if slow else None, "chunks_slow": round_up(slow, chunk)}
        out.append(row)
    return out


ADMISSION_TABLE = [
    ("D s", "deadline_s"),
    ("n ≥ b/(D − a)", "n"),
    ("SMs in whole MPS chunks", "chunks"),
    ("n with a, b + 2 SE", "n_slow"),
    ("SMs in whole chunks", "chunks_slow"),
]


def sms_per_chunk(loaded: results.Results) -> int:
    """The MPS partition granularity the cells recorded; 1 if none did."""
    chunks = {
        loaded.manifest(c["cell"]).get("tenancy", {}).get("sms_per_chunk") for c in loaded.cells
    } - {None}
    if len(chunks) > 1:
        raise ValueError(f"cells recorded different SMs per MPS chunk: {chunks}")
    return chunks.pop() if chunks else 1


# ---- table 2: predictions ----


def write_prediction_template(path: Path, sms: list[int]) -> bool:
    """Write an empty predictions file, one row per SM count. Never overwrites; True if written."""
    if path.exists():
        return False
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PREDICTION_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for count in sms:
            writer.writerow({"verified_sms": count})
    return True


def read_predictions(path: Path) -> list[dict]:
    """The rows of the predictions file that have a statistic and at least one prediction."""
    if not path.exists():
        return []
    filled = []
    for row in results.read_csv(path):
        if not row.get("statistic") or not (
            row.get("predicted_frame_ms") or row.get("predicted_engine_ms")
        ):
            continue
        if row["statistic"] not in STATISTICS:
            raise ValueError(
                f"{path}: statistic {row['statistic']!r} is not one of {list(STATISTICS)}"
            )
        filled.append(
            row
            | {
                "verified_sms": int(row["verified_sms"]),
                "predicted_frame_ms": results.number(row.get("predicted_frame_ms") or ""),
                "predicted_engine_ms": results.number(row.get("predicted_engine_ms") or ""),
            }
        )
    return filled


def error(measured: float | None, predicted: float | None) -> float | None:
    if measured is None or predicted is None:
        return None
    return r1(measured - predicted)


def prediction_errors(
    rows: list[dict], frames: dict[str, list[dict]], predictions: list[dict]
) -> list[dict]:
    """Measured minus predicted (ms) for every one-tenant cell with a prediction at its SM count."""
    out = []
    for prediction in predictions:
        name = prediction["statistic"]
        for r in rows:
            if r["tenants"] != 1 or r["sms"] != prediction["verified_sms"]:
                continue
            f = frames[r["cell"]]
            frame, engine = stat(f, "frame_ms", name), stat(f, "engine_ms", name)
            predicted_frame = prediction["predicted_frame_ms"]
            written = prediction.get("written_on") or None
            out.append(
                {
                    "cell": r["cell"],
                    "cell_id": r["cell_id"],
                    "sms": r["sms"],
                    "statistic": name,
                    "reference_run": prediction.get("reference_run"),
                    "frame_ms": frame,
                    "predicted_frame_ms": predicted_frame,
                    "frame_error_ms": error(frame, predicted_frame),
                    "engine_ms": engine,
                    "predicted_engine_ms": prediction["predicted_engine_ms"],
                    "engine_error_ms": error(engine, prediction["predicted_engine_ms"]),
                    "slowest_frame_ms": stat(f, "frame_ms", "max"),
                    "frames_over_prediction": (
                        sum(v > predicted_frame for v in values(f, "frame_ms"))
                        if predicted_frame is not None
                        else None
                    ),
                    "answered": r["answered"],
                    # A cell that started before the prediction was written is not an
                    # independent check of it (#14 step 5).
                    "ran_before_prediction": (
                        None
                        if not written or not r["wall_start"]
                        else r["wall_start"][:10] < written
                    ),
                }
            )
    return out


ERROR_TABLE = [
    ("cell", "cell"),
    ("SMs", "sms"),
    ("statistic", "statistic"),
    ("frame ms", "frame_ms"),
    ("predicted", "predicted_frame_ms"),
    ("frame error ms", "frame_error_ms"),
    ("engine ms", "engine_ms"),
    ("predicted", "predicted_engine_ms"),
    ("engine error ms", "engine_error_ms"),
    ("slowest frame ms", "slowest_frame_ms"),
    ("frames over predicted frame time", "frames_over_prediction"),
    ("ran before prediction", "ran_before_prediction"),
]


def repeat_spread(rows: list[dict], frames: dict[str, list[dict]]) -> list[dict]:
    """Per cell_id with more than one repeat: the range of frame and engine p50 and p99."""
    by_id: dict[str, list[dict]] = {}
    for r in rows:
        by_id.setdefault(r["cell_id"], []).append(r)
    out = []
    for cell_id, repeats in by_id.items():
        if len(repeats) < 2:
            continue
        row = {"cell_id": cell_id, "repeats": len(repeats)}
        for key in ("frame_p50", "frame_p99", "engine_p50", "engine_p99"):
            found = [r[key] for r in repeats if r[key] is not None]
            row[key] = f"{min(found)} to {max(found)}" if found else None
            row[f"{key}_range"] = r1(max(found) - min(found)) if found else None
        out.append(row)
    return out


SPREAD_TABLE = [
    ("cell", "cell_id"),
    ("repeats", "repeats"),
    ("frame p50 ms", "frame_p50"),
    ("range", "frame_p50_range"),
    ("frame p99 ms", "frame_p99"),
    ("range", "frame_p99_range"),
    ("engine p50 ms", "engine_p50"),
    ("range", "engine_p50_range"),
    ("engine p99 ms", "engine_p99"),
    ("range", "engine_p99_range"),
]


# ---- table 3: deadlines ----


def time_sliced_baseline(row: dict, rows: list[dict]) -> dict | None:
    """The first time-sliced cell with the same tenants, load and period; None if that is `row`."""
    for other in rows:
        if (
            other["sharing"] == "timeslice"
            and other["tenants"] == row["tenants"]
            and other["load"] == row["load"]
            and other["period_s"] == row["period_s"]
        ):
            return None if other is row else other
    return None


def deadline_rows(rows: list[dict], frames: dict[str, list[dict]], deadlines_s: list[float]):
    """Tenant 0's misses at each deadline. A frame with no answer, or never sent, is a miss.

    In an interrupted cell, the frames the interrupt cut short do not count (see
    scheduled_count); they are listed as cut short.
    """
    out = []
    for r in rows:
        baseline = time_sliced_baseline(r, rows)
        answered = values(frames[r["cell"]], "frame_ms")
        for deadline_s in deadlines_s or [r.get("budget_s") or r["period_s"]]:
            late = sum(v > deadline_s * 1000 for v in answered)
            out.append(
                {
                    "cell": r["cell_id"],
                    "setting": r["setting"],
                    "tenant": results.MEASURED_TENANT,
                    "period_s": r["period_s"],
                    "deadline_s": deadline_s,
                    "time_origin": r.get("time_origin", "arrival"),
                    "scheduled": r["scheduled"],
                    "unanswered": r["scheduled"] - len(answered),
                    "cut_short": r["cut_short"] if r["interrupted"] else None,
                    "misses": late + r["scheduled"] - len(answered),
                    "baseline": baseline["cell_id"] if baseline else None,
                    "p50_minus_baseline_ms": error(
                        r["frame_p50"], baseline and baseline["frame_p50"]
                    ),
                    "p99_minus_baseline_ms": error(
                        r["frame_p99"], baseline and baseline["frame_p99"]
                    ),
                }
            )
    return out


DEADLINE_TABLE = [
    ("cell", "cell"),
    ("setting", "setting"),
    ("tenant", "tenant"),
    ("T s", "period_s"),
    ("D s", "deadline_s"),
    ("time origin", "time_origin"),
    ("scheduled", "scheduled"),
    ("unanswered", "unanswered"),
    ("cut short by interrupt", "cut_short"),
    ("misses", "misses"),
    ("time-sliced baseline", "baseline"),
    ("frame p50 − baseline ms", "p50_minus_baseline_ms"),
    ("frame p99 − baseline ms", "p99_minus_baseline_ms"),
]


def plot_sharing_misses(loaded: results.Results, rows: list[dict], path: Path) -> None:
    """Miss rate against deadline for cells with neighbours, and the full-device reference."""
    ps.apply()
    reference = full_device_reference(rows)
    shown = [r for r in rows if r["tenants"] > 1 or r is reference]
    if not shown:
        return
    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 2.4))
    longest = max(
        [r["frame_max"] or 0 for r in shown] + [1000 * (r["period_s"] or 0) for r in shown]
    )
    dashes = iter(ps.DASHES * len(shown))
    for r in shown:
        deadlines, rates = miss_rate_curve(loaded.records(r["cell"]), longest * 1.2 / 1000)
        alone = r is reference
        ax.step(
            deadlines,
            100 * rates,
            where="post",
            color=ps.BLUE if alone else ps.ORANGE,
            ls="-" if alone else next(dashes),
            lw=1.1,
            label=f"{r['cell_id']}: {r['setting']}",
        )
    ax.set_xlabel("deadline $D$ (s), from release")
    ax.set_ylabel("frames that miss $D$ (%)")
    ax.set_ylim(-2, 103)
    ax.grid(axis="y")
    fig.legend(loc="lower center", ncol=1, fontsize=ps.F_SMALL, handlelength=2.6)
    printed = ps.footnote(fig, ps.D_MEANS, "Unanswered frames miss every deadline.")
    legend_in, notes_in = 0.13 * len(shown), 0.11 * printed
    fig.set_figheight(2.2 + legend_in + notes_in)
    for legend in fig.legends:
        legend.set_bbox_to_anchor((0.5, notes_in / fig.get_figheight()))
    fig.tight_layout(rect=(0, (legend_in + notes_in + 0.05) / fig.get_figheight(), 1, 1))
    ps.save(fig, path)


def plot_clocks(rows: list[dict], frames: dict[str, list[dict]], path: Path) -> None:
    """Per frame: GPU clock at send and during service (a), and the clock ramp (b)."""
    ps.apply()
    fig, axes = plt.subplots(1, 2, figsize=(ps.WIDTH_IN, 2.8))
    positions = np.arange(len(rows))
    for i, r in enumerate(rows):
        f = frames[r["cell"]]
        for key, colour, offset in [
            ("gpu_at_send_mhz", ps.ORANGE, -0.15),
            ("gpu_during_mhz", ps.BLUE, 0.15),
        ]:
            ys = values(f, key)
            axes[0].scatter(np.full(len(ys), i + offset), ys, s=4, color=colour, alpha=0.5, lw=0)
        ys = values(f, "gpu_ramp_ms")
        axes[1].scatter(np.full(len(ys), i), ys, s=4, color=ps.INK, alpha=0.5, lw=0)
    axes[0].scatter([], [], s=8, color=ps.ORANGE, label="at send")
    axes[0].scatter([], [], s=8, color=ps.BLUE, label="during service (median)")
    axes[0].legend(fontsize=ps.F_SMALL, loc="center right")
    axes[0].set_ylabel("GPU clock (MHz)")
    axes[1].set_ylabel("send to clock at its service median (ms)")
    for ax, letter, title in [(axes[0], "a", "GPU clock"), (axes[1], "b", "clock ramp")]:
        ax.set_xticks(positions, [r["cell_id"] for r in rows], rotation=60, ha="right")
        ax.set_ylim(bottom=0)
        ax.grid(axis="y")
        ps.panel_title(ax, letter, title)
    fig.tight_layout()
    ps.save(fig, path)


def write_frames(frames: dict[str, list[dict]], out: Path) -> None:
    """Each cell's per-frame table to out/<cell>.csv. Derived: never into the results folder."""
    out.mkdir(parents=True, exist_ok=True)
    for cell, rows in frames.items():
        with (out / f"{cell}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FRAME_COLUMNS, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: "" if v is None else v for k, v in row.items()})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path, help="a results folder written by harness.collect")
    parser.add_argument(
        "--deadline",
        type=float,
        action="append",
        metavar="S",
        help="deadline in seconds for the deadline table; repeat for several (default: each T)",
    )
    parser.add_argument(
        "--admit",
        type=float,
        action="append",
        metavar="S",
        help="deadline in seconds for the admission rule n >= b / (D - a); repeat for several",
    )
    parser.add_argument(
        "--predictions", type=Path, help="predictions CSV (default: <folder>/predictions.csv)"
    )
    parser.add_argument(
        "--init-predictions",
        action="store_true",
        help="write an empty predictions file, one row per SM count, if there is none",
    )
    parser.add_argument("--frames", type=Path, metavar="DIR", help="write DIR/<cell>.csv per frame")
    parser.add_argument(
        "--asked-sms",
        default=",".join(map(str, ASKED_SMS)),
        help="SM counts the experiment asks for; those no cell ran are marked unavailable",
    )
    args = parser.parse_args()

    loaded = results.load(args.folder)
    rows, frames = cell_rows(loaded)
    asked = tuple(int(s) for s in args.asked_sms.split(","))
    predictions_path = args.predictions or args.folder / "predictions.csv"

    print("## Cells (tenant 0)\n")
    print(markdown(rows, CELL_TABLE))
    for cell, reason in loaded.skipped().items():
        print(f"skipped before its first frame: {cell} ({reason})")
    masks = {r["pg_mask"] for r in rows}
    print(f"power-gating masks: {sorted(m or 'unrecorded' for m in masks)}")
    reference = full_device_reference(rows)
    print(
        "full-device reference: "
        + (f"{reference['cell']} ({reference['sms']} SMs)" if reference else "unavailable")
    )
    unavailable = [s for s in asked if s not in {r["sms"] for r in rows if r["tenants"] == 1}]
    print(f"asked-for SM counts with no one-tenant cell: {unavailable or 'none'}\n")

    print("## SM-count fit: t(n) = a + b / n over one-tenant cells, one point per cell (p50)\n")
    fits, residuals = fit_rows(rows)
    print(describe_fit("frame time", fits["frame_p50"]))
    print(describe_fit("engine time", fits["engine_p50"]) + "\n")
    print(markdown(residuals, FIT_RESIDUAL_TABLE))
    if fits["frame_p50"] is not None and args.admit:
        chunk = sms_per_chunk(loaded)
        print(f"Admission rule on frame time; MPS gives SMs in chunks of {chunk}.")
        print("Blank n: D <= a, no SM count meets D.\n")
        print(markdown(admission_rows(fits["frame_p50"], args.admit, chunk), ADMISSION_TABLE))

    print("## Prediction error (measured − predicted; positive = slower than predicted)\n")
    if args.init_predictions:
        one_tenant_sms = sorted(
            {r["sms"] for r in rows if r["tenants"] == 1 and r["sms"]}, reverse=True
        )
        if write_prediction_template(predictions_path, one_tenant_sms):
            print(f"wrote an empty predictions file: {predictions_path}")
    predictions = read_predictions(predictions_path)
    if predictions:
        print(markdown(prediction_errors(rows, frames, predictions), ERROR_TABLE))
    else:
        print(f"no predictions filled in yet ({predictions_path})\n")
    spread = repeat_spread(rows, frames)
    print("### Across repeats\n")
    print(markdown(spread, SPREAD_TABLE) if spread else "one repeat of each cell so far\n")

    print("## Deadline check\n")
    columns = DEADLINE_TABLE
    if not any(r["interrupted"] for r in rows):  # the column only for interrupted cells
        columns = [c for c in DEADLINE_TABLE if c[1] != "cut_short"]
    print(markdown(deadline_rows(rows, frames, args.deadline), columns))

    figures = args.folder / results.FIGURES
    figures.mkdir(exist_ok=True)
    plot_sm_curve(rows, frames, asked, figures / "sm_curve.png")
    plot_sharing_misses(loaded, rows, figures / "sharing_misses.png")
    plot_clocks(rows, frames, figures / "clocks.png")
    print(f"figures: {figures}/sm_curve, sharing_misses, clocks (.png, .pdf)")
    if args.frames is not None:
        write_frames(frames, args.frames)
        print(f"per-frame tables: {args.frames}")


if __name__ == "__main__":
    main()
