"""Read the frozen pilot from Git. No models, devices or third-party packages needed."""

import csv
import io
import json
import math
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

REV = "b1bc160989d02383919a5c31e5dccf65076a6b86"
TABLES = "results/2026-12-19-phase4-validation/tables"


def read(name):
    return subprocess.check_output(
        ["git", "show", f"{REV}:{TABLES}/{name}"],
        cwd=Path(__file__).resolve().parent,
        text=True,
    )


def score(ticks):
    """Count old or absent observations on nine fixed 25-tick windows."""
    assert [t["tick"] for t in ticks] == list(range(1, 276))
    return sum(
        t["observation"] is None or t["observation"] < 25 * ((t["tick"] - 1) // 25)
        for t in ticks[25:250]
    )


def tail_profile(blocks):
    """Descriptive statistics for one arm, tenant and interval, in milliseconds."""
    if len(blocks) < 2 or any(not times for times in blocks.values()):
        raise ValueError("Need at least two nonempty starts")
    values = [x for times in blocks.values() for x in times]
    if any(not math.isfinite(x) or x <= 0 for x in values):
        raise ValueError("Expected finite positive durations")
    # Inclusive percentiles use the linear order statistic at (n - 1) * p.
    q = statistics.quantiles(values, n=100, method="inclusive")
    medians = {b: statistics.median(times) for b, times in blocks.items()}
    return {
        "n": len(values),
        "p50_ms": q[49],
        "p95_ms": q[94],
        "p99_ms": q[98],
        "max_ms": max(values),
        "spread_ms": q[98] - q[49],
        "ratio": q[98] / q[49],
        "start_medians_ms": medians,
    }


def paired_tail(control, treatment):
    """Input must be complete, aligned lists per block. Do not impute missed calls."""
    if control.keys() != treatment.keys():
        raise ValueError("Block IDs differ")
    base, test = tail_profile(control), tail_profile(treatment)
    predicted, residuals, scales = [], {}, {}
    for block, before in control.items():
        if len(before) < 2:
            raise ValueError("Need at least two matched observations per start")
        pairs = list(zip(before, treatment[block], strict=True))
        scale = scales[block] = statistics.median(y / x for x, y in pairs)
        predicted.extend(scale * x for x in before)
        residuals[block] = [y - scale * x for x, y in pairs]
    flags = {b: sum(x > 20 for x in rows) for b, rows in residuals.items()}
    predicted_p99 = statistics.quantiles(predicted, n=100, method="inclusive")[98]
    return {
        "delta_p99_ms": test["p99_ms"] - base["p99_ms"],
        "delta_spread_ms": test["spread_ms"] - base["spread_ms"],
        "delta_ratio": test["ratio"] - base["ratio"],
        "predicted_p99_ms": predicted_p99,
        "excess_ms": test["p99_ms"] - predicted_p99,
        "scales": scales,
        "residuals_ms": residuals,
        "flags_per_start": flags,
        "flagged_starts": sum(count > 0 for count in flags.values()),
    }


def show_pilot_tails(groups):
    """Monitor treatments illustrate the analysis only. Robot timing excludes priming."""
    for stack in ("a", "b"):
        inputs = {"off": {}, "on": {}}
        for label, start, end in (
            ("engine", "t_engine_submit", "t_engine_ready"),
            ("application", "t_scheduled", "t_usable"),
        ):
            blocks = {"off": {}, "on": {}}
            for cell, rows in groups.items():
                _, kind, number, arm, *_ = cell.split("-")
                if kind != stack:
                    continue
                calls = rows if stack == "a" else rows[1:]
                inputs[arm][number] = [(r["tile_id"], r["control_tick"]) for r in calls]
                blocks[arm][number] = [1000 * (float(r[end]) - float(r[start])) for r in calls]
            assert inputs["off"] == inputs["on"] and len(inputs["off"]) == 10
            for arm, times in blocks.items():
                stats = tail_profile(times)
                print(
                    stack,
                    label,
                    arm,
                    {k: round(v, 3) for k, v in stats.items() if k != "start_medians_ms"},
                )
            contrast = paired_tail(blocks["off"], blocks["on"])
            print(
                stack,
                label,
                "on minus off",
                {k: round(v, 3) for k, v in contrast.items() if not isinstance(v, dict)},
            )


def main():
    groups = defaultdict(list)
    for row in csv.DictReader(io.StringIO(read("requests.csv"))):
        groups[row["cell"]].append(row)
    satellite = []
    robot = {}
    margins, slack, offsets = [], [], Counter()
    for cell, rows in sorted(groups.items()):
        _, stack, number, arm, *_ = cell.split("-")
        rows.sort(key=lambda r: int(r["req_id"]))
        assert [int(r["req_id"]) for r in rows] == list(range(10))
        assert all(r["outcome"] == "ok" for r in rows)
        if stack == "a":
            if arm == "off":
                for r in rows:
                    ms = 1000 * (float(r["t_engine_ready"]) - float(r["t_engine_submit"]))
                    satellite.append((ms, number))
            continue
        m = json.loads(read(f"manifests/{cell}.json"))
        assert m["complete"] and m["control"] == dict(
            hz=30, chunk=50, refill=25, dim=6, episode=int(number)
        )
        ticks = m["control_ticks"]
        assert all(t["request"] is not None for t in ticks)
        assert [int(r["control_tick"]) for r in rows] == list(range(0, 250, 25))
        assert not rows[0]["deadline"]
        for r in rows[1:]:
            usable = float(r["t_usable"])
            assert usable <= float(r["deadline"])
            first = next(t for t in ticks if t["request"] == int(r["req_id"]))
            assert first["observation"] == int(r["control_tick"])
            if arm == "off":
                offsets[first["tick"] - first["observation"]] += 1
                margins.append(1000 * (first["scheduled"] - usable))
                slack.append(1000 * (float(r["deadline"]) - usable))
        robot[number, arm] = ([r["tile_id"] for r in rows], ticks)

    assert len(satellite) == 100 and len(robot) == 20 and len(margins) == 90
    show_pilot_tails(groups)
    ranked = sorted(satellite, reverse=True)
    print("Gemma off, slowest ten by start", Counter(n for _, n in ranked[:10]))
    print("Ranks 10 and 11 (slowest first), ms", ranked[9:11])
    changes = Counter()
    for i in range(10):
        ids, off = robot[f"{i:02}", "off"]
        other_ids, on = robot[f"{i:02}", "on"]
        assert ids == other_ids
        delta = Counter(a["observation"] - b["observation"] for a, b in zip(off, on, strict=True))
        changes.update(delta)
        print(
            i,
            "old or empty / 225 (off, on)",
            score(off),
            score(on),
            "changed / 275",
            275 - delta[0],
        )
    print("Source tick off minus on", changes)
    print("Off, ticks until first use", offsets)
    print(
        "Min refill slack, median margin to first use (ms)", min(slack), statistics.median(margins)
    )
    # One delay at a time. All prior chunks cover the next tick in this pilot.
    assert min(margins) >= 0 and min(slack) > 20 and max(offsets) < 25
    for delay in (2, 5, 10, 20):
        print(f"First uses displaced by +{delay} ms", sum(m < delay for m in margins), "/ 90")


if __name__ == "__main__":
    main()
