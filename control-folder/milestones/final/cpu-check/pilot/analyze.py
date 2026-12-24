"""Extract and audit the CPU/MPS pilot. No device access required.

Run with Python 3.11+ and the pilot directory as argument to extract.
Run without arguments to regenerate results from the compact CSV files.
"""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parent
SEQUENCES = ("ABDC", "BCAD", "CDBA", "DACB")


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_ticks(records, ticks):
    require([x["tick"] for x in ticks] == list(range(1, 276)), "missing tick")
    first = {}
    old = empty = late = 0
    for t in ticks:
        i = t["tick"]
        valid = [
            r
            for r in records
            if r["outcome"] == "ok"
            and r["control_tick"] < i <= r["control_tick"] + 50
            and (
                r["control_tick"] == 0 or round(r["t_usable"] * 1e9) <= round(t["scheduled"] * 1e9)
            )
        ]
        r = max(valid, key=lambda q: q["control_tick"], default=None)
        require(t["request"] == (r["req_id"] if r else None), "wrong selected request")
        if r:
            require(t["observation"] == r["control_tick"], "wrong source")
            first.setdefault(r["req_id"], i)
            if 26 <= i <= 250 and t["observation"] < 25 * ((i - 1) // 25):
                old += 1
        else:
            empty += 1
        late += int(t["dispatch"] - t["scheduled"] > 1 / 30)
    return first, old, empty, late


def extract(root, partial=False):
    groups, scores, requests = [], [], []
    frozen = read(root / "READY.json")
    for name, expected in frozen["files"].items():
        f = Path(name)
        if f.parent.name == "configs":
            local = root / "configs" / f.name
        elif f.parent.name == "thor-cpu-mps-pilot":
            local = root / f.name
        else:
            # External harness dependency. Check if the original checkout is present.
            if not f.exists():
                continue
            local = f
        require(hashlib.sha256(local.read_bytes()).hexdigest() == expected, "frozen source changed")
    raw = read(root / "queue.json")["rows"]
    require(len(raw) == 16, "queue length")
    digest = {}
    for row in raw:
        if row["status"] != "complete":
            require(partial, f"unfinished row {row['order']}")
            continue
        arm, ep, order = row["arm"], row["episode"], row["order"]
        require(SEQUENCES[ep][(order - 1) % 4] == arm and (order - 1) // 4 == ep, "order")
        require(row["load"] == ("memory" if arm in "BD" else "compute"), "worker assignment")
        run = row["attempts"][-1]
        require(run["complete"] and not run["smoke"], "invalid attempt")
        g = root / "attempts" / Path(run["directory"]).name
        meta = read(g / "manifest.json")
        require(meta["complete"] and meta["cleanup"]["verified"], "cleanup")
        mps = meta["mps"]
        require(mps["sms_verified"] == [10, 10] and len(set(mps["partitions"])) == 2, "partition")
        count = 1 + int(arm in "CD")
        require(len(meta["tenants"]) == count, "tenant count")
        start, end = meta["start_usage"], meta["end_usage"]
        dt = end["at"] - start["at"]
        duty = [
            (end["cpu_ns"][str(i)] - start["cpu_ns"][str(i)]) / (dt * 1e9) for i in range(10, 14)
        ]
        meters = meta["meters"]
        require(sorted(m["cpu"] for m in meters) == [10, 11, 12, 13], "worker IDs")
        require(all((m["bytes"] > 0) == (arm in "BD") for m in meters), "worker load")
        bw = sum(m["bytes"] / m["wall_s"] / 1e9 for m in meters)
        origin = read(g / "prime-go.json")["at"]
        require(
            meta["load"]["ready_s"] <= start["at"] <= origin and end["at"] >= origin + 275 / 30,
            "load window",
        )
        clock = [
            e["values"]
            for e in lines(g / "reference-platform.jsonl")
            if origin <= e["start"] <= origin + 275 / 30
        ]
        bg = [
            int(bool(e["holders"]))
            for e in lines(g / "background-activity.jsonl")
            if origin <= e["t"] <= origin + 275 / 30
        ]
        require(clock and bg, "missing platform readings")

        def frequencies(suffix):
            return ",".join(
                sorted({v for rec in clock for k, v in rec.items() if k.endswith(suffix)})
            )

        groups.append(
            dict(
                order=order,
                episode=ep,
                arm=arm,
                attempt=g.name,
                duration_s=run["ended"] - run["started"],
                cpu_gbs=bw,
                min_duty=min(duty),
                cpu_duty=",".join(f"{v:.6f}" for v in duty),
                clock_samples=len(clock),
                cpu_khz=frequencies("scaling_cur_freq"),
                gpu_hz=frequencies("gpu-gpc-0/cur_freq"),
                emc_hz=frequencies("bwmgr/cur_freq"),
                foreign_samples=sum(bg),
                samples=len(bg),
            )
        )
        intervals = {}
        for t in range(count):
            p = g / f"tenant-{t}"
            info = read(p / "manifest.json")
            require(
                info["complete"] and info["driver_sms"] == 10 and info["torch_sms"] == 10, "SMs"
            )
            require(info["cpus"] == list(range(5 * t, 5 * t + 5)), "CPU set")
            require(
                info["job"]["arm"] == arm
                and info["inputs"]["episode"] == ep
                and info["worker_sha256"]
                == hashlib.sha256((root / "sharing_tenant.py").read_bytes()).hexdigest(),
                "policy identity",
            )
            h = info["decoded_inputs_sha256"]
            require(digest.setdefault(ep, h) == h, "input mismatch")
            records = lines(p / "records.jsonl")
            calls = read(p / "policy_calls.json")
            ticks = read(p / "control_ticks.json")
            require(
                all(abs(z["scheduled"] - origin - z["tick"] / 30) < 1e-8 for z in ticks), "origin"
            )
            first, old, empty, late = audit_ticks(records, ticks)
            intervals[t] = [
                (r["t_engine_submit"], r["t_engine_ready"])
                for r in records
                if r["control_tick"] > 0
            ]
            require(len([r for r in records if r["control_tick"] == 0]) == 1, "prime count")
            scores.append(
                dict(
                    episode=ep,
                    arm=arm,
                    tenant=t,
                    inputs=h,
                    sm=info["driver_sms"],
                    predictions=len(records),
                    ticks=len(ticks),
                    old=old,
                    scored=225,
                    empty=empty,
                    late_by_period=late,
                    emitter_flags=len(read(p / "emitter_faults.json")),
                    max_flag_ms=max(
                        (1000 * x["late_s"] for x in read(p / "emitter_faults.json")), default=0.0
                    ),
                )
            )
            for r in records:
                n = r["req_id"]
                require(
                    r["outcome"] == "ok" and not r["error"] and r["t_usable"] is not None,
                    "bad reply",
                )
                matches = [
                    c
                    for c in calls
                    if r["t_engine_start"] <= c["start"] <= c["end"] <= r["t_engine_ready"]
                ]
                require(len(matches) == 1, "call alignment")
                c = matches[0]
                slack = (
                    (r["deadline"] - r["t_usable"]) * 1000 if r["deadline"] is not None else None
                )
                require((slack is None) == (r["control_tick"] == 0), "deadline")
                requests.append(
                    dict(
                        episode=ep,
                        arm=arm,
                        tenant=t,
                        request=n,
                        tick=r["control_tick"],
                        tile=r["tile_id"],
                        engine_ms=1000 * (r["t_engine_ready"] - r["t_engine_submit"]),
                        app_ms=1000 * (r["t_usable"] - r["t_scheduled"]),
                        call_ms=(c["end"] - c["start"]) * 1000,
                        thread_ms=c["thread_cpu_ns"] / 1e6,
                        first=first.get(n),
                        slack_ms=slack,
                        miss=int(slack is not None and slack < 0),
                        digest=c["digest"],
                    )
                )
        hits = []
        if count == 2:
            for a, b in intervals[0]:
                occupied = sum(max(0, min(b, d) - max(a, c)) for c, d in intervals[1])
                hits.append(occupied / (b - a))
        groups[-1].update(
            target_refills=len(intervals[0]),
            with_peer_overlap=sum(x > 0 for x in hits),
            mean_peer_overlap=mean(hits) if hits else None,
        )
    if partial:
        print(
            len(groups),
            "groups",
            len(requests),
            "predictions",
            sum(x["ticks"] for x in scores),
            "ticks audited",
        )
        if groups:
            print(
                "min duty",
                min(x["min_duty"] for x in groups),
                "clock sets",
                {(r["cpu_khz"], r["gpu_hz"], r["emc_hz"]) for r in groups},
            )
        return
    recovery = read(root / "recovery.json")
    require(
        recovery["finished"]
        and recovery["success"]
        and recovery["clock_restore"]["verified"]
        and recovery["process_cleanup_verified"],
        "unverified cleanup",
    )
    require(len(groups) == 16 and len(scores) == 24 and len(digest) == 4, "incomplete")
    save("groups.csv", groups)
    save("dispatch.csv", scores)
    save("predictions.csv", requests)


def summarize():
    def table(name):
        with (OUT / name).open() as f:
            return list(csv.DictReader(f))

    requests = table("predictions.csv")
    scores = table("dispatch.csv")
    groups = table("groups.csv")
    stats, contrasts = [], []
    by_key = defaultdict(dict)
    for r in requests:
        if r["tick"] == "0":
            continue
        k = (r["arm"], int(r["tenant"]), int(r["episode"]))
        i = (int(r["tick"]), r["tile"])
        require(i not in by_key[k], "duplicate input")
        by_key[k][i] = r

    def pct(values, p):
        a = sorted(values)
        q = (len(a) - 1) * p
        j = int(q)
        return a[j] + (q - j) * (a[math.ceil(q)] - a[j])

    for arm, t in [("A", 0), ("B", 0), ("C", 0), ("D", 0), ("C", 1), ("D", 1)]:
        samples = [r for ep in range(4) for r in by_key[arm, t, ep].values()]
        ticks = [s for s in scores if s["arm"] == arm and int(s["tenant"]) == t]
        engine = [float(x["engine_ms"]) for x in samples]
        stats.append(
            dict(
                arm=arm,
                tenant=t,
                refills=len(samples),
                median=median(engine),
                p95=pct(engine, 0.95),
                sample_p99=pct(engine, 0.99),
                maximum=max(engine),
                min_slack=min(float(x["slack_ms"]) for x in samples),
                max_application=max(float(x["app_ms"]) for x in samples),
                misses=sum(int(x["miss"]) for x in samples),
                **{
                    k: sum(int(s[k]) for s in ticks)
                    for k in ("ticks", "old", "scored", "empty", "late_by_period", "emitter_flags")
                },
            )
        )
    unmatched = []
    # DA is an additional descriptive comparison of both loads vs arithmetic alone.
    for pair in ("BA", "CA", "BC", "DC", "DB", "DA"):
        tr, base = pair
        episodes = []
        all_diffs = []
        for ep in range(4):
            x, y = by_key[tr, 0, ep], by_key[base, 0, ep]
            if x.keys() != y.keys():
                unmatched.append(
                    dict(
                        pair=pair,
                        episode=ep,
                        only_treatment=sorted(x.keys() - y.keys()),
                        only_control=sorted(y.keys() - x.keys()),
                    )
                )
                continue
            keys = sorted(x)
            ratios = [float(x[k]["engine_ms"]) / float(y[k]["engine_ms"]) for k in keys]
            diffs = {
                m: [float(x[k][m]) - float(y[k][m]) for k in keys]
                for m in ("engine_ms", "call_ms", "thread_ms")
            }
            olds = {
                s["arm"]: int(s["old"])
                for s in scores
                if s["tenant"] == "0" and int(s["episode"]) == ep
            }
            episodes.append(
                dict(
                    pair=pair,
                    episode=ep,
                    matched=len(keys),
                    change_pct=100 * (median(ratios) - 1),
                    extra_old=olds[tr] - olds[base],
                    equal_actions=sum(x[k]["digest"] == y[k]["digest"] for k in keys),
                    **{m: mean(v) for m, v in diffs.items()},
                )
            )
            all_diffs.extend(diffs["engine_ms"])
        contrasts.extend(episodes)
        if len(episodes) == 4:
            changes = [e["change_pct"] for e in episodes]
            print(
                pair,
                "by episode",
                *[round(v, 2) for v in changes],
                "median",
                round(median(changes), 2),
                "extra old",
                mean(e["extra_old"] for e in episodes),
                "matched",
                len(all_diffs),
                "equal actions",
                sum(e["equal_actions"] for e in episodes),
                "mean engine difference",
                round(mean(all_diffs), 2),
            )
        else:
            print(pair, "full comparison withheld")
    save("arms.csv", stats)
    if contrasts:
        save("episodes.csv", contrasts)
    (OUT / "unmatched.json").write_text(json.dumps(unmatched, indent=2) + "\n")
    for row in stats:
        print(
            row["arm"],
            row["tenant"],
            row["refills"],
            *[
                round(row[k], 2)
                for k in (
                    "median",
                    "p95",
                    "sample_p99",
                    "maximum",
                    "old",
                    "misses",
                    "empty",
                    "min_slack",
                )
            ],
        )
    print("Min worker duty", min(float(r["min_duty"]) for r in groups))
    print("Median logical GB/s", median(float(r["cpu_gbs"]) for r in groups if r["arm"] in "BD"))
    print("Observed clocks", sorted({(r["cpu_khz"], r["gpu_hz"], r["emc_hz"]) for r in groups}))
    print(
        "Foreign GPU holder samples",
        sum(int(r["foreign_samples"]) for r in groups),
        "of",
        sum(int(r["samples"]) for r in groups),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract(Path(sys.argv[1]), "--partial" in sys.argv)
    if "--partial" not in sys.argv:
        summarize()
