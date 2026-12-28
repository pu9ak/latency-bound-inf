"""What the memory-isolation runs say (harness/blocks.py makes them).

    uv run python -m harness.isolation table DIR              # one line per run
    uv run python -m harness.isolation curves DIR/curves      # counter calibration, both curves
    uv run python -m harness.isolation settings CONFIG        # after g1 or caps: effect, settings
    uv run python -m harness.isolation verdict DIR            # after g3 or main: kill criteria
    uv run python -m harness.isolation robot DIR              # after robots: each task, each arm
    uv run python -m harness.isolation interference DIR       # who else used the CPU or the GPU
    uv run python -m harness.isolation figure DIR --out FILE  # the paper figure
    uv run python -m harness.isolation save DIR --out FOLDER  # copy raw runs into results/

`--undisturbed` leaves out the runs in which other programs used the cores that the run measures
(harness.interference sets the limits). Report both.

Everything is computed from the raw files of usable runs (harness.blocks.usable). DIR is a step's
folder on the Thor, or the raw/ folder of its saved copy in results/, where long files are gzipped.

An epoch is one camera period. It is missed if any stream's frame is late or dropped, because
the cameras' result needs all streams (EdgePace counts it this way). A model call is missed if
its answer comes after the deadline, or never.
"""

import argparse
import csv
import getpass
import gzip
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from harness import config as config_module
from harness.blocks import ARMS, POLICIES, runs
from harness.interference import disturbance
from harness.records import RequestRecord

GPU_CEILING_GBPS = 256.0  # the most the GPU can read, measured (results/2026-12-19 memory speeds)
CAMERAS_ALONE_LIMIT_PCT = 0.5  # of epochs; above it the sensor load itself does not fit
# What g1 counts as an effect worth the full experiment. Our choice, fixed before the first run.
SLOWER_PCT, MORE_MISSES_POINTS = 5.0, 1.0
# Another program can also disturb a run through memory alone, with little processor time (a
# labmate's `sed` moved 35 GB in one second). Set after the pilot, before any main run: in quiet
# pilot runs the CPU's traffic stayed within 7.5 GB/s of the run's median second.
BURST_GBPS = 10.0
BURST_SECONDS_LIMIT_PCT = 2.0
OTHER_PEOPLE = re.compile(rb"/(data/projects|home)/(?!%s/)[\w.-]+/" % getpass.getuser().encode())
GZIP_ABOVE_BYTES = 20_000  # saved copies: longer CSV and log files are gzipped
BEND = 1.10  # a curve bends where latency is first this many times its value without traffic
# Two-sided 95% points of Student's t, by degrees of freedom; 1.96 is close enough beyond.
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23}
# A robot task without a deadline of its own gets this many times its p99 with the GPU idle, at
# most its period: Ripple's rule and the slack it uses for its detailed results.
SLACK = 1.5
TRAFFIC = ("cpu_rd_bytes", "cpu_wr_bytes", "gpu_rd_bytes", "gpu_wr_bytes")


def stored(path: Path) -> Path | None:
    """The file, or its gzipped copy, or None."""
    zipped = path.with_name(path.name + ".gz")
    return path if path.exists() else zipped if zipped.exists() else None


def open_stored(path: Path):
    found = stored(path) or path
    return gzip.open(found, "rt", newline="") if found.suffix == ".gz" else found.open(newline="")


def read_columns(path: Path) -> dict[str, np.ndarray]:
    """A CSV's numeric columns; others are left as text."""
    with open_stored(path) as f:
        rows = list(csv.reader(f))
    columns = {}
    for name, values in zip(rows[0], zip(*rows[1:], strict=True), strict=True):
        try:
            columns[name] = np.array(values, dtype=float)
        except ValueError:
            columns[name] = np.array(values)
    return columns


def percentile(values, q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else math.nan


def summary(run: Path) -> dict:
    """One run's numbers, over the measured time: first release to one period after the last."""
    manifest = json.loads((run / "manifest.json").read_text())
    records = [RequestRecord(**json.loads(line)) for line in (run / "records.jsonl").open()]
    begin = records[0].t_scheduled
    end = records[-1].t_scheduled + manifest["cadence_s"]
    row = {"run": run.name, "cell": manifest["cell_id"], "block": manifest["label"],
           "sms": manifest["tenancy"]["sms_per_tenant"]}  # fmt: skip
    if manifest["gpu_side"] == "model":
        late = [r.t_last_token is None or r.t_last_token > r.deadline for r in records]
        served = [r for r in records if r.t_last_token is not None]
        latency = [(r.t_last_token - r.t_scheduled) * 1e3 for r in served]
        busy = [
            sum(v for k, v in r.engine_stages_ms.items() if k not in ("preprocess", "paused"))
            for r in served
        ]
        row |= {
            "calls": len(records),
            "model_miss": 100 * float(np.mean(late)),
            "latency_p50": percentile(latency, 50),
            "latency_p99": percentile(latency, 99),
            "latency_max": max(latency, default=math.nan),
            "busy_ms": percentile(busy, 50),
        }
    if manifest["sensor"].startswith("cameras"):
        frames = read_columns(run / "cameras.csv")
        hz = manifest["sensor_settings"]["hz"]
        inside = (frames["t_release"] >= begin) & (frames["t_release"] < end)
        ok = frames["outcome"][inside] == "ok"
        spent = (frames["t_done"] - frames["t_release"])[inside]
        late = ~ok | (spent > 1 / hz)
        epochs, index = np.unique(frames["epoch"][inside], return_inverse=True)
        slowest = np.zeros(len(epochs))  # an epoch takes as long as its slowest stream
        np.maximum.at(slowest, index, np.where(ok, spent, 1 / hz) * 1e3)
        row |= {
            "epochs": len(epochs),
            "epoch_p50": percentile(slowest, 50),
            "epoch_p99": percentile(slowest, 99),
            "camera_miss": 100 * float(np.mean(np.bincount(index, late) > 0)),
            "frame_miss": 100 * float(np.mean(late)),
            "frame_cpu_ms": percentile(frames["cpu_ms"][inside][ok], 50),
            "frame_bytes": float(np.mean(frames["bytes"][inside][ok])),
        }
    if stored(run / "robot.csv") and not manifest["sensor"].endswith("-arithmetic"):
        row["tasks"] = robot_tasks(run, begin, end)
    row |= disturbed_by(run, manifest, begin, end)
    if stored(run / "dram.csv"):
        dram = read_columns(run / "dram.csv")
        inside = (dram["t_monotonic"] >= begin) & (dram["t_monotonic"] < end)
        t, total = dram["t_monotonic"][inside], np.zeros(inside.sum())
        for name in TRAFFIC:
            counted = dram[name][inside]
            total += counted
            row[name.removesuffix("_bytes")] = (counted[-1] - counted[0]) / (t[-1] - t[0]) / 1e9
        row["traffic_bursts"] = traffic_bursts(
            t, sum(dram[name][inside] for name in TRAFFIC if name.startswith("cpu_"))
        )
        row["disturbed"] = (
            row.get("disturbed", False) or row["traffic_bursts"] > BURST_SECONDS_LIMIT_PCT
        )
        window = max(1, round(1 / 30 / float(np.median(np.diff(t)))))  # about one camera period
        rates = (total[window:] - total[:-window]) / (t[window:] - t[:-window]) / 1e9
        row |= {"dram": (total[-1] - total[0]) / (t[-1] - t[0]) / 1e9, "dram_busiest": max(rates)}
    return row


def traffic_bursts(t: np.ndarray, counted: np.ndarray) -> float:
    """% of the seconds in which the CPU cores moved far more memory than in the run's quiet ones.

    Our own CPU work repeats at least ten times a second, so its traffic per second is steady.
    """
    marks = np.interp(np.arange(t[0], t[-1], 1.0), t, counted)
    per_second = np.diff(marks) / 1e9
    if len(per_second) < 10:
        return 0.0
    return 100 * float(np.mean(per_second > np.percentile(per_second, 10) + BURST_GBPS))


def robot_tasks(run: Path, begin: float, end: float) -> dict[str, dict]:
    """Per task: the time of every job released in [begin, end) (infinite if dropped), and more."""
    jobs = read_columns(run / "robot.csv")
    inside = (jobs["t_release"] >= begin) & (jobs["t_release"] < end)
    result = {}
    for name in dict.fromkeys(jobs["task"]):
        mine = inside & (jobs["task"] == name)
        ok = jobs["outcome"][mine] == "ok"
        spent = np.where(ok, (jobs["t_done"] - jobs["t_release"])[mine] * 1e3, math.inf)
        result[str(name)] = {
            "ms": spent,
            "cpu_ms": percentile(jobs["cpu_ms"][mine][ok], 50),
            "mb": percentile(jobs["bytes"][mine][ok], 50) / 1e6,
            "waited_ms": float(np.sum(jobs["waited_ms"][mine])),
        }
    return result


def disturbed_by(run: Path, manifest: dict, begin: float, end: float) -> dict:
    """Other programs during the run: on the measured CPU cores, and on the GPU."""
    samples = manifest.get("process_monitor", {}).get("samples", [])
    others = {p["name"].split("/")[-1] for s in samples for p in s.get("processes", [])}
    row: dict = {"gpu_others": ", ".join(sorted(others))}
    if stored(run / "interference.csv"):
        settings = manifest["sensor_settings"]
        with open_stored(run / "interference.csv") as f:
            rows = list(csv.DictReader(f))
        cores = {*settings["cpus"], *settings["model_cpus"]}
        sensor, mine = manifest["sensor"], len(settings["cpus"])
        if sensor == "none":
            mine = 0
        elif sensor.startswith("robot-"):
            robot = settings["robot"]
            tasks = robot["sets"][sensor.removeprefix("robot-").removesuffix("-arithmetic")]
            mine = sum(len(robot["tasks"][t]["cpus"]) for t in tasks)
        row |= disturbance(rows, cores, begin, end, mine)
    return row


def summaries(folder: Path, undisturbed: bool = False) -> list[dict]:
    """The latest usable run of every cell and block."""
    rows = [summary(paths[-1]) for _, paths in sorted(runs(folder).items())]
    return [r for r in rows if not (undisturbed and r.get("disturbed"))]


# --- the bandwidth-latency curves ---


def curve_points(folder: Path) -> list[dict]:
    """Per point: ns per load of the victim, true load traffic, and what the counters saw."""
    with (folder / "points.csv").open(newline="") as f:
        points = list(csv.DictReader(f))
    rows = defaultdict(list)
    with open_stored(folder / "curves.csv") as f:
        for r in csv.DictReader(f):
            rows[r["point"]].append(r)
    result = []
    for point in points:
        mine = rows[point["point"]]
        chase = [r for r in mine if r["kind"] == "chase"]
        load = [r for r in mine if r["kind"] == "load"]
        begin = max(min(float(r["t_start"]) for r in group) for group in (chase, load) if group)
        end = min(max(float(r["t_end"]) for r in group) for group in (chase, load) if group)
        inside = [r for r in chase if float(r["t_start"]) >= begin and float(r["t_end"]) <= end]
        ns = [(float(r["t_end"]) - float(r["t_start"])) / float(r["count"]) * 1e9 for r in inside]
        dram = read_columns(folder / f"dram-{int(point['point']):03d}.csv")
        keep = (dram["t_monotonic"] >= begin) & (dram["t_monotonic"] <= end)
        t = dram["t_monotonic"][keep]
        counted = {
            name: (dram[name][keep][-1] - dram[name][keep][0]) / (t[-1] - t[0]) / 1e9
            for name in TRAFFIC
        }
        # CPU threads stream side by side; GPU kernels run one after another, with short gaps.
        moved = sum(float(r["count"]) / (float(r["t_end"]) - float(r["t_start"])) for r in load)
        if point["aggressor"] == "gpu":
            begins, ends = ([float(r[k]) for r in load] for k in ("t_start", "t_end"))
            moved = sum(float(r["count"]) for r in load) / (max(ends) - min(begins))
        result.append(point | counted | {"ns": percentile(ns, 50), "moved": moved / 1e9})
    return result


def bend(points: list[dict], victim: str, aggressor: str) -> tuple[float, float]:
    """The traffic (GB/s, all of it) from which latency stays above BEND, and the most reached."""
    quiet = float(np.median([p["ns"] for p in points
                             if p["victim"] == victim and p["aggressor"] == "none"]))  # fmt: skip
    mine = [p for p in points if p["victim"] == victim and p["aggressor"] == aggressor]
    levels = []
    for kind, work in sorted({(p["kind"], p["work"]) for p in mine}):
        group = [p for p in mine if (p["kind"], p["work"]) == (kind, work)]
        levels.append((float(np.median([sum(p[n] for n in TRAFFIC) for p in group])),
                       float(np.median([p["ns"] for p in group]))))  # fmt: skip
    levels.sort()
    above = math.nan
    for traffic, ns in reversed(levels):
        if ns <= BEND * quiet:
            break
        above = traffic
    return above, levels[-1][0]


def print_curves(folder: Path) -> None:
    print("victim aggressor kind  work   moved  counted rd/wr GB/s (aggressor's side)   ns/load")
    for p in sorted(curve_points(folder), key=lambda p: (p["victim"], p["aggressor"], p["kind"],
                                                         -int(p["work"]))):  # fmt: skip
        side = "cpu" if p["aggressor"] != "gpu" else "gpu"
        read, write = p[f"{side}_rd_bytes"], p[f"{side}_wr_bytes"]
        print(f"{p['victim']:6} {p['aggressor']:9} {p['kind']:5} {p['work']:>4} {p['moved']:7.1f} "
              f"{read:7.1f} {write:7.1f} {'':22} {p['ns']:7.1f}")  # fmt: skip
    print(f"\nwhere latency rises by {100 * (BEND - 1):.0f}% (nan: never):")
    for victim in ("cpu", "gpu"):
        for aggressor in ("cpu", "gpu"):
            above, most = bend(curve_points(folder), victim, aggressor)
            print(f"  {victim} latency under {aggressor} traffic: from {above:.0f} GB/s "
                  f"(measured up to {most:.0f})")  # fmt: skip
    print("\ncounted / moved at full rate (a copy moves as much out as in):")
    for side in ("cpu", "gpu"):
        for kind in ("read", "copy"):
            chosen = [
                p for p in curve_points(folder)
                if p["aggressor"] == side and p["kind"] == kind and p["work"] == "0"
            ]  # fmt: skip
            if chosen:
                parts = 2 if kind == "copy" else 1
                ratio = [
                    np.mean([p[f"{side}_{way}_bytes"] / (p["moved"] / parts) for p in chosen])
                    for way in ("rd", "wr")
                ]
                print(f"  {side} {kind}: read {ratio[0]:.2f}, write {ratio[1]:.2f}")


# --- after g1: is there an effect, and the values that later steps need ---


def mean_rows(rows: list[dict]) -> dict[str, dict]:
    """The repeats of each cell, averaged."""
    by_cell = defaultdict(list)
    for r in rows:
        by_cell[r["cell"]].append(r)
    return {
        cell: {k: float(np.mean([r[k] for r in group])) for k, v in group[0].items()
               if isinstance(v, (int, float)) and all(k in r for r in group)} | {"runs": len(group)}
        for cell, group in by_cell.items()
    }  # fmt: skip


def effect(alone: dict, both: dict, time: str, miss: str) -> tuple[bool, str]:
    """Whether one side got slower or missed more next to the other, and by how much."""
    slower = 100 * (both[time] / alone[time] - 1)
    more = both[miss] - alone[miss]
    found = slower >= SLOWER_PCT or more >= MORE_MISSES_POINTS
    return found, (f"{alone[time]:.1f} -> {both[time]:.1f} ms ({slower:+.1f}%), "
                   f"missed {alone[miss]:.2f} -> {both[miss]:.2f}%")  # fmt: skip


def screen(cells: dict[str, dict]) -> list[tuple[str, bool, str]]:
    """Both directions of every g1 cell that ran a model next to cameras."""
    found = []
    for name, both in cells.items():
        match = re.fullmatch(r"g1-(\w+-\d+sm)-(cameras.*)", name)
        if not match:
            continue
        model, cameras = cells.get(f"g1-{match[1]}"), cells.get(f"g1-{match[2]}")
        if cameras:
            result = effect(cameras, both, "epoch_p50", "camera_miss")
            found.append((f"{match[2]} next to {match[1]}", *result))
        if model:
            result = effect(model, both, "latency_p50", "model_miss")
            found.append((f"{match[1]} next to {match[2]}", *result))
    return found


def print_settings(config_path: Path) -> None:
    config = config_module.load(config_path)
    cells = mean_rows(summaries(config.harness.runs_dir / "g1"))
    print(f"An effect is {SLOWER_PCT:.0f}% more time (median) or {MORE_MISSES_POINTS:.0f} point "
          "more misses.")  # fmt: skip
    for what, found, numbers in screen(cells):
        print(f"  {'EFFECT' if found else 'none  '}  {what}: {numbers}")
    print("\nThe models alone:")
    for policy in POLICIES:
        deadline_ms = config.policies[policy].deadline_s * 1e3
        for name, r in cells.items():
            if re.fullmatch(rf"g1-{policy}-\d+sm", name):
                word = "meets" if r["latency_p99"] <= deadline_ms else "MISSES"
                print(f"  {name}: p50 {r['latency_p50']:.0f}, p99 {r['latency_p99']:.0f} ms, "
                      f"{word} {deadline_ms:.0f} ms; {r['dram']:.0f} GB/s, "
                      f"busiest {r['dram_busiest']:.0f}")  # fmt: skip
    print("\nFor the config:")
    if cameras := cells.get("g1-cameras"):
        word = "fine" if cameras["camera_miss"] < CAMERAS_ALONE_LIMIT_PCT else "TOO MANY"
        print(f"  cameras alone miss {cameras['camera_miss']:.2f}% ({word})")
        print(f"  [sensor] arithmetic_ms = {cameras['frame_cpu_ms']:.2f}")
    for policy in POLICIES:
        if r := cells.get(f"g1-{policy}-{config.policies[policy].sms}sm"):
            print(f"  [policies.{policy}] arithmetic_ms = {r['busy_ms']:.1f}")
    for name, r in sorted(mean_rows(summaries(config.harness.runs_dir / "caps")).items()):
        misses = r.get("camera_miss", r.get("model_miss"))
        print(f"  {name}: {misses:.2f}% missed, {r['dram']:.0f} GB/s")


# --- after g3 and main: the claim, row by row ---


def paired(rows: list[dict], policy: str, metric: str, arm: str, base: str) -> np.ndarray:
    """arm - base in each block that has both, in points or ms."""
    values = {(r["cell"], r["block"]): r[metric] for r in rows if metric in r}
    blocks = sorted({r["block"] for r in rows})
    pairs = [(values.get((f"{policy}-{arm}", b)), values.get((f"{policy}-{base}", b)))
             for b in blocks]  # fmt: skip
    return np.array([a - b for a, b in pairs if a is not None and b is not None])


def interval(differences: np.ndarray) -> tuple[float, float, float]:
    """Mean and 95% interval of the block differences (paired t)."""
    n = len(differences)
    mean = float(np.mean(differences)) if n else math.nan
    if n < 2:
        return mean, math.nan, math.nan
    half = T95.get(n - 1, 1.96) * float(np.std(differences, ddof=1)) / math.sqrt(n)
    return mean, mean - half, mean + half


def verdicts(rows: list[dict], policy: str) -> list[str]:
    """The protocol's three kill criteria for one policy, in words."""

    def mean(metric: str, arm: str, base: str) -> float:
        return interval(paired(rows, policy, metric, arm, base))[0]

    lines = []
    effects = {}
    for who, metric, base, control in [
        ("model makes cameras miss", "camera_miss", "A1", "A5"),
        ("cameras make model miss", "model_miss", "A2", "A4"),
    ]:
        effect, other = mean(metric, "A3", base), mean(metric, control, base)
        effects[metric] = effect
        if math.isnan(effect) or math.isnan(other):
            lines.append(f"{who}: not enough runs")
        elif effect < 1:
            lines.append(f"{who}: DROP, only {effect:+.2f} points")
        elif other > effect / 2:
            lines.append(f"{who}: DROP, {control} without memory traffic gives {other:+.2f} "
                         f"of {effect:+.2f} points")  # fmt: skip
        else:
            lines.append(f"{who}: holds, {effect:+.2f} points ({control}: {other:+.2f})")
    for who, metric in [("cameras", "camera_miss"), ("model", "model_miss")]:
        change = mean(metric, "A6", "A3")
        if math.isnan(change):
            lines.append(f"the cap helps the {who}: not enough runs")
        elif change > 0:
            lines.append(f"the cap helps the {who}: DROP, it adds {change:+.2f} points")
        elif effects[metric] >= 1:
            removed = -change / effects[metric]
            word = "holds" if removed >= 0.5 else "DROP"
            lines.append(f"the cap helps the {who}: {word}, removes {100 * removed:.0f}% "
                         "of the added misses")  # fmt: skip
        else:
            lines.append(f"the cap helps the {who}: nothing to remove")
    return lines


def deadlines(rows: list[dict], manifest: dict, policy: str, work: str) -> dict[str, float]:
    """Each robot task's deadline in ms: its own, or SLACK x p99 over all A1 runs."""
    robot = manifest["sensor_settings"]["robot"]
    alone = [r["tasks"] for r in rows if r["cell"] == f"{policy}-{work}-A1"]
    result = {}
    for name in robot["sets"][work]:
        task = robot["tasks"][name]
        times = np.concatenate([t[name]["ms"] for t in alone]) if alone else np.array([])
        result[name] = task["deadline_ms"] or min(
            SLACK * percentile(times[np.isfinite(times)], 99), 1e3 / task["hz"]
        )
    return result


def print_robot(folder: Path, undisturbed: bool = False) -> None:
    """Every task in every arm: median, p99, misses, and the p99's change in each block's pair."""
    rows = summaries(folder, undisturbed)
    latest = next(iter(runs(folder).values()))[-1]
    manifest = json.loads((latest / "manifest.json").read_text())
    sets = manifest["sensor_settings"]["robot"]["sets"]
    for policy in POLICIES:
        for work in sets:
            mine = {arm: [r for r in rows if r["cell"] == f"{policy}-{work}-{arm}"] for arm in ARMS}
            if not mine["A1"]:
                continue
            due = deadlines(rows, manifest, policy, work)
            print(f"\n{policy} next to {work}")
            print(f"  {'task':9}{'arm':>4}{'runs':>5}{'p50 ms':>9}{'p99 ms':>9}{'due ms':>8}"
                  f"{'missed %':>10}{'p99 vs A1, mean [95%]':>28}{'MB/job':>9}{'CPU ms':>8}"
                  f"{'waited ms/run':>15}")  # fmt: skip
            for name, limit in due.items():
                base = {r["block"]: percentile(r["tasks"][name]["ms"], 99) for r in mine["A1"]}
                for arm in ("A1", "A3", "A5", "A6"):
                    tasks = [r["tasks"][name] for r in mine[arm]]
                    if not tasks:
                        continue
                    ms = np.concatenate([t["ms"] for t in tasks])
                    change = np.array([
                        100 * (percentile(r["tasks"][name]["ms"], 99) / base[r["block"]] - 1)
                        for r in mine[arm] if r["block"] in base
                    ])  # fmt: skip
                    mean, low, high = interval(change)
                    against = "" if arm == "A1" else f"{mean:+.1f}% [{low:+.1f}, {high:+.1f}]"
                    print(f"  {name:9}{arm:>4}{len(tasks):5}{percentile(ms, 50):9.2f}"
                          f"{percentile(ms, 99):9.2f}{limit:8.1f}{100 * np.mean(ms > limit):10.2f}"
                          f"{against:>28}{np.mean([t['mb'] for t in tasks]):9.1f}"
                          f"{np.mean([t['cpu_ms'] for t in tasks]):8.1f}"
                          f"{np.mean([t['waited_ms'] for t in tasks]):15.1f}")  # fmt: skip
            print(f"  {'model':9}{'arm':>4}{'runs':>5}{'p50 ms':>9}{'p99 ms':>9}"
                  f"{'':8}{'missed %':>10}{'p99 vs A2, mean [95%]':>28}{'GB/s':>9}")  # fmt: skip
            mine["A2"] = [r for r in rows if r["cell"] == f"{policy}-robot-A2"]
            base = {r["block"]: r["latency_p99"] for r in mine["A2"]}
            for arm in ("A2", "A3", "A4", "A6"):
                if not mine[arm]:
                    continue
                values = {
                    k: float(np.mean([r[k] for r in mine[arm]]))
                    for k in ("latency_p50", "latency_p99", "model_miss", "dram")
                }
                mean, low, high = interval(np.array([
                    100 * (r["latency_p99"] / base[r["block"]] - 1)
                    for r in mine[arm] if r["block"] in base
                ]))  # fmt: skip
                against = "" if arm == "A2" else f"{mean:+.1f}% [{low:+.1f}, {high:+.1f}]"
                print(f"  {'':9}{arm:>4}{len(mine[arm]):5}{values['latency_p50']:9.1f}"
                      f"{values['latency_p99']:9.1f}{'':8}{values['model_miss']:10.2f}{against:>28}"
                      f"{values['dram']:9.1f}")  # fmt: skip


def print_interference(folder: Path) -> None:
    """Every run, usable or not: other programs on the measured cores and on the GPU."""
    print(f"{'run':44}{'others, % of cores':>20}{'worst second':>14}{'kernel':>8}"
          f"{'sensor waited':>15}{'memory bursts':>15}  verdict")  # fmt: skip
    found = {}
    for path in sorted(folder.glob("*/records.jsonl")):
        if path.stat().st_size == 0:
            continue
        r = summary(path.parent)
        words = [f"GPU also used by {r['gpu_others']}"] if r["gpu_others"] else []
        if "others_cpu" not in r:
            print(f"{r['run'][:43]:44}{'not recorded':>20}{'':37}"
                  f"{r.get('traffic_bursts', 0):13.1f} %  {'; '.join(words)}")  # fmt: skip
            continue
        if r["disturbed"]:
            words.append(f"CPU DISTURBED by {r['others_top']}")
        print(f"{r['run'][:43]:44}{r['others_cpu']:20.2f}{r['others_worst_s']:14.1f}"
              f"{r['kernel_cpu']:8.2f}{r['sensor_waited']:13.2f} %"
              f"{r.get('traffic_bursts', 0):13.1f} %  "
              f"{'; '.join(words) or 'clean'}")  # fmt: skip
        found[r["run"]] = bool(words)
    print(f"\n{sum(found.values())} of {len(found)} runs had company")


def print_verdict(folder: Path, undisturbed: bool = False) -> None:
    rows = summaries(folder, undisturbed)
    for policy in POLICIES:
        if not any(r["cell"].startswith(f"{policy}-A") for r in rows):
            continue
        print(f"\n{policy}")
        for metric, arm, base in [
            ("camera_miss", "A3", "A1"), ("camera_miss", "A5", "A1"), ("camera_miss", "A6", "A1"),
            ("model_miss", "A3", "A2"), ("model_miss", "A4", "A2"), ("model_miss", "A6", "A2"),
            ("latency_p50", "A3", "A2"), ("latency_p50", "A4", "A2"),
        ]:  # fmt: skip
            differences = paired(rows, policy, metric, arm, base)
            mean, low, high = interval(differences)
            print(f"  {metric:12} {arm} - {base}: {mean:+7.2f}  [{low:+.2f}, {high:+.2f}]  "
                  f"n = {len(differences)}")  # fmt: skip
        extra = [mean_of(rows, f"{policy}-{arm}", "dram") for arm in ARMS]
        print(
            "  DRAM GB/s   " + "  ".join(f"{a} {v:.0f}" for a, v in zip(ARMS, extra, strict=True))
        )
        for line in verdicts(rows, policy):
            print(f"  {line}")


def mean_of(rows: list[dict], cell: str, metric: str) -> float:
    values = [r[metric] for r in rows if r["cell"] == cell and metric in r]
    return float(np.mean(values)) if values else math.nan


def figure(folder: Path, out: Path) -> None:
    """One row per model: camera epochs missed, and the model's answer time. A dot is a run."""
    import matplotlib.pyplot as plt

    from harness import paper_style as ps

    ps.apply()
    rows = summaries(folder)
    config = config_module.load(Path(json.loads(
        (next(iter(runs(folder).values()))[-1] / "manifest.json").read_text())["config_path"]
    ))  # fmt: skip
    present = [p for p in POLICIES if any(r["cell"].startswith(f"{p}-A") for r in rows)]
    names = {"pi05": "pi0.5", "oft": "OpenVLA-OFT", "llama": "Llama-3.1-8B"}
    panels = [
        ("camera_miss", {"A1": "alone", "A3": "+ model", "A5": "+ GPU\narithmetic",
                         "A6": "+ model,\ncapped"}, "camera periods missed (%)"),
        ("latency_p99", {"A2": "alone", "A3": "+ cameras", "A4": "+ CPU\narithmetic",
                         "A6": "+ cameras,\ncapped"}, "answer time, p99 (ms)"),
    ]  # fmt: skip
    fig, axes = plt.subplots(len(present), 2, figsize=(ps.WIDTH_IN, 1.7 * len(present)),
                             squeeze=False, layout="constrained")  # fmt: skip
    for line, policy in enumerate(present):
        for ax, letter, (metric, arms, label) in zip(axes[line], "ab", panels, strict=True):
            for x, arm in enumerate(arms):
                values = [r[metric] for r in rows if r["cell"] == f"{policy}-{arm}"]
                color = ps.ORANGE if arm == "A3" else ps.BLUE
                spread = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else [0.0]
                ax.plot(x + np.array(spread[: len(values)]), values, "o", ms=3, color=color,
                        mfc="none" if arm in ("A4", "A5") else color)  # fmt: skip
                if values:
                    ax.hlines(np.mean(values), x - 0.25, x + 0.25, color=ps.INK, lw=ps.LW)
            ax.set_xticks(range(len(arms)), arms.values())
            ax.set_ylabel(label)
            ax.set_ylim(bottom=0)
            ax.set_title(f"({letter}{line + 1}) {names[policy]}")
            if metric == "latency_p99":
                deadline = config.policies[policy].deadline_s * 1e3
                ax.axhline(deadline, color=ps.INK, lw=ps.LW, ls=ps.DEADLINE_LS)
    ps.save(fig, out.with_suffix(""))


def print_table(folder: Path, undisturbed: bool = False) -> None:
    columns = ["block", "sms", "camera_miss", "epoch_p50", "epoch_p99", "model_miss",
               "latency_p50", "latency_p99", "dram", "dram_busiest"]  # fmt: skip
    print(f"{'cell':16}" + "".join(f"{c:>13}" for c in columns))
    for r in summaries(folder, undisturbed):
        cells = [r.get(c) for c in columns]
        text = [f"{v:13.2f}" if isinstance(v, float) else f"{v if v is not None else '-':>13}"
                for v in cells]  # fmt: skip
        print(f"{r['cell']:16}" + "".join(text))


ACTIONS = {
    "table": print_table,
    "curves": print_curves,
    "settings": print_settings,
    "verdict": print_verdict,
    "robot": print_robot,
    "interference": print_interference,
}
FILTERED = ("table", "verdict", "robot")


def save(folder: Path, out: Path) -> None:
    """Copy a step's raw files to out/raw, long ones gzipped. Never overwrites a saved run."""
    for source in sorted(p for p in folder.iterdir() if (p / "manifest.json").exists()):
        target = out / "raw" / source.name
        if target.exists():
            print(f"already saved: {source.name}")
            continue
        part = target.with_name(
            target.name + ".part"
        )  # an interrupted copy is not mistaken for one
        shutil.rmtree(part, ignore_errors=True)
        part.mkdir(parents=True)
        for file in sorted(source.iterdir()):
            if file.stat().st_size > GZIP_ABOVE_BYTES and file.suffix in (".csv", ".log"):
                with file.open("rb") as a, open(part / f"{file.name}.gz", "wb") as raw:
                    with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as b:
                        shutil.copyfileobj(a, b)
            elif file.stat().st_size:
                # The repository is public: labmates' names in their programs' paths stay out.
                (part / file.name).write_bytes(
                    OTHER_PEOPLE.sub(rb"/\1/labmate/", file.read_bytes())
                )
        part.rename(target)
        print(f"saved: {source.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=[*ACTIONS, "figure", "save"])
    parser.add_argument("path", type=Path)
    parser.add_argument("--out", type=Path, default=Path("isolation"))
    parser.add_argument("--undisturbed", action="store_true", help="without disturbed runs")
    args = parser.parse_args()
    if args.what == "figure":
        figure(args.path, args.out)
    elif args.what == "save":
        save(args.path, args.out)
    elif args.what in FILTERED:
        ACTIONS[args.what](args.path, args.undisturbed)
    else:
        ACTIONS[args.what](args.path)


if __name__ == "__main__":
    main()
