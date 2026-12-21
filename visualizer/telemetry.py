"""Harness device samples in a capture (#17 "Import the harness device samples", #43).

A capture with `--device-samples` runs the harness's own samplers (harness.device.DeviceSampler:
power and clocks every 10 ms, the memory clock every 0.1 s; GpuUtilization: nvidia-smi load) for
the traced frames and writes power.csv and gpu_util.csv into the bundle, stamped on
CLOCK_MONOTONIC. meta.json names the run (the bundle id), the producer and the clock domain.

Records are keyed by (run ID, source, metric): importing the same files again replaces the
series, so there is one series per measurement. A series is overlaid on the frame timeline only
when its run ID is the capture's and its clock domain is CLOCK_MONOTONIC with the trace's session
start known; otherwise it is kept "shown separately", with the reason, and never drawn on the
timeline (a harness cell from another run, or samples on another clock).

    uv run python -m visualizer.telemetry <bundle dir> --cell <harness cell dir>   # import a cell
"""

import argparse
import csv
import json
from pathlib import Path

POWER = {"gpu_w": "W", "board_w": "W", "gpu_mhz": "MHz", "memory_mhz": "MHz"}
UTIL = {"gpu_util_pct": "%"}
CLOCK = "CLOCK_MONOTONIC"


def read_series(path: Path, units: dict[str, str]) -> dict[str, list[tuple[float, float]]]:
    out: dict[str, list[tuple[float, float]]] = {m: [] for m in units}
    if not path.exists():
        return {}
    for row in csv.DictReader(path.open()):
        t = float(row["t"])
        for metric in units:
            value = row.get(metric)
            if value not in (None, "", "nan"):
                out[metric].append((t, float(value)))
    return {m: s for m, s in out.items() if s}


def samples(run_dir: Path, run_id: str, source: str, clock: str) -> dict[str, dict]:
    """Every series in run_dir's power.csv and gpu_util.csv, keyed "run|source|metric"."""
    out = {}
    for path, units in ((run_dir / "power.csv", POWER), (run_dir / "gpu_util.csv", UTIL)):
        for metric, series in read_series(path, units).items():
            key = f"{run_id}|{source}|{metric}"
            out[key] = {"run_id": run_id, "source": source, "metric": metric,
                        "unit": units[metric], "clock": clock, "file": path.name,
                        "samples": series}  # fmt: skip
    return out


def merge(store: dict, new: dict) -> dict:
    """Import `new` into `store`: one series per (run, source, metric); a repeat replaces."""
    return store | new


def overlay_check(series: dict, run_id: str, session_start_ns: int | None) -> str | None:
    """Why this series may not be drawn on the capture's timeline; None when it may."""
    if series["run_id"] != run_id:
        return f"another run ({series['run_id']}), not this capture ({run_id})"
    if series["clock"] != CLOCK:
        return f"clock {series['clock']}, not {CLOCK}"
    if session_start_ns is None:
        return "the trace has no session start on the system clock"
    return None


def per_frame(series: dict, frames: list[dict], ends: list[int], base_ns: int) -> dict:
    """The series inside each frame's GPU span, as [t_us from the frame start, value]."""
    out = {}
    for f, end in zip(frames, ends, strict=True):
        a, b = f["t0_ns"], end
        out[str(f["index"])] = [
            [round((t * 1e9 - base_ns - a) / 1e3, 1), v] for t, v in series["samples"]
            if a <= t * 1e9 - base_ns <= b
        ]  # fmt: skip
    return out


def for_bundle(
    bundle_dir: Path, meta: dict, frames: list, ends: list, base_ns: int | None
) -> dict | None:
    """The bundle's telemetry: its own samples (when recorded) plus imported ones."""
    store: dict = {}
    own = meta.get("device_samples")
    if own:
        store = merge(store, samples(bundle_dir, own["run_id"], own["producer"], own["clock"]))
    imported = bundle_dir / "telemetry-imports.json"
    if imported.exists():
        for entry in json.loads(imported.read_text()):
            store = merge(store, samples(Path(entry["dir"]), entry["run_id"], entry["source"],
                                         entry["clock"]))  # fmt: skip
    if not store:
        return None
    out = {"overlaid": {}, "separate": {}}
    for key, series in store.items():
        why = overlay_check(series, bundle_dir.name, base_ns)
        summary = {k: series[k] for k in ("run_id", "source", "metric", "unit", "clock", "file")}
        summary["n"] = len(series["samples"])
        if why is None:
            out["overlaid"][key] = summary | {"frames": per_frame(series, frames, ends, base_ns)}
        else:
            out["separate"][key] = summary | {"why": why}
    return out


def import_cell(bundle_dir: Path, cell_dir: Path) -> list:
    """Record a harness cell's device samples as an import of this bundle (idempotent)."""
    manifest = json.loads((cell_dir / "manifest.json").read_text())
    path = bundle_dir / "telemetry-imports.json"
    entries = json.loads(path.read_text()) if path.exists() else []
    entry = {"dir": str(cell_dir), "run_id": f"{manifest['cell_id']}@{manifest['wall_start']}",
             "source": "harness controller (DEV)", "clock": CLOCK}  # fmt: skip
    entries = [e for e in entries if e["dir"] != entry["dir"]] + [entry]
    path.write_text(json.dumps(entries, indent=2) + "\n")
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--cell", type=Path, required=True, help="harness cell directory")
    args = parser.parse_args()
    entries = import_cell(args.bundle_dir, args.cell)
    print(f"{len(entries)} import(s) recorded in {args.bundle_dir / 'telemetry-imports.json'}; "
          "rebuild the bundle to apply")  # fmt: skip


if __name__ == "__main__":
    main()
