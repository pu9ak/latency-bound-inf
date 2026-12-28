"""Export a trace and audit request markers, clocks, PIDs and kernel intervals."""

import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

from campaign_common import command, write


def union(spans):
    result = []
    for a, b in sorted(spans):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1] = (result[-1][0], max(b, result[-1][1]))
        else:
            result.append((a, b))
    return result


def intersect(a, b):
    return union([(max(x, p), min(y, q)) for x, y in a for p, q in b if max(x, p) < min(y, q)])


def duration(spans):
    return sum(b - a for a, b in union(spans)) / 1e6


def export(directory):
    manifest = json.loads((directory / "manifest.json").read_text())
    report = dict(run_id=manifest["run_id"], valid=False, gaps=[], requests=[])
    output = directory / "profile.sqlite"
    trace = directory / "profile.nsys-rep"
    if not output.exists():
        command(
            ["nsys", "export", "--type=sqlite", "--output=" + str(output), str(trace)], timeout=180
        )
    db = sqlite3.connect("file:" + str(output) + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    if (
        not {"NVTX_EVENTS", "CUPTI_ACTIVITY_KIND_KERNEL", "TARGET_INFO_SESSION_START_TIME"}
        <= tables
    ):
        raise RuntimeError(f"Missing required trace tables: {tables}")
    base = db.execute("select systemClockNs from TARGET_INFO_SESSION_START_TIME").fetchone()[0]
    markers = {}
    for r in db.execute(
        "select n.start,n.end,coalesce(n.text,s.value) text from NVTX_EVENTS n "
        "left join StringIds s on s.id=n.textId where n.end is not null"
    ):
        match = re.fullmatch(r"campaign tenant (\d+) request (\d+)", r["text"] or "")
        if match:
            key = tuple(map(int, match.groups()))
            if key in markers:
                raise RuntimeError("Duplicate request marker")
            markers[key] = (r["start"], r["end"])
    names = dict(db.execute("select id,value from StringIds"))
    kernels = [
        dict(r) for r in db.execute("select * from CUPTI_ACTIVITY_KIND_KERNEL order by start")
    ]
    slices, open_slices = [], {}
    background = {}
    background_path = directory / "background-activity.jsonl"
    if background_path.exists():
        for line in background_path.read_text().splitlines():
            sample = json.loads(line)
            background.update({int(pid): info for pid, info in sample["holders"].items()})
    if "GPU_CONTEXT_SWITCH_EVENTS" in tables:
        for r in db.execute(
            "select * from GPU_CONTEXT_SWITCH_EVENTS where gpuId=0 order by timestamp,seqNo"
        ):
            key = (r["globalPid"], r["contextId"])
            if r["tag"] == 8:
                open_slices[key] = r["timestamp"]
            elif r["tag"] == 7 and key in open_slices:
                slices.append(
                    (open_slices.pop(key), r["timestamp"], (r["globalPid"] >> 24) & 0xFFFFFF)
                )
    if not slices:
        report["gaps"].append("GPU context residency unavailable")
    if not any("METRIC" in table for table in tables):
        report["gaps"].append("Device memory counters unavailable")
    foreign_slices = [(a, b) for a, b, pid in slices if pid in background]
    context_rows = []
    for pid in sorted({pid for _, _, pid in slices}):
        spans = [(a, b) for a, b, p in slices if p == pid]
        context_rows.append(
            dict(
                pid=pid,
                owner=background.get(pid, {}).get("owner"),
                observed_background=pid in background,
                context_residency_ms=duration(spans),
                switches=len(spans),
            )
        )
    write(
        directory / "background-contexts.json",
        dict(
            contexts=context_rows,
            available=bool(slices),
            note="Context residency is not active SM time. Unmapped PIDs remain unassigned.",
        ),
    )
    rows, checked = [], set()
    for tenant, info in enumerate(manifest["tenants"]):
        records = [
            json.loads(line)
            for line in (directory / f"tenant-{tenant}/records.jsonl").read_text().splitlines()
        ]
        calls = {r["req_id"]: r for r in info["calls"] if r["req_id"] >= 0}
        pid = info["pid"][0]
        own = [(a, b) for a, b, p in slices if p == pid]
        partitioned = manifest["job"]["condition"].startswith("P")
        streams = {}
        for record in records:
            if record["t_send"] is None:
                continue
            key = (tenant, record["req_id"])
            if key not in markers or record["req_id"] not in calls:
                raise RuntimeError(f"Unmatched marker: {key}")
            checked.add(key)
            start, end = markers[key]
            call = calls[record["req_id"]]
            if not (call["marker_before_ns"] <= start + base <= call["marker_after_ns"]):
                raise RuntimeError("Independent marker bracket rejects session clock map")
            selected = [
                k
                for k in kernels
                if ((k["globalPid"] >> 24) & 0xFFFFFF) == pid
                and k["start"] >= start
                and k["end"] <= end
            ]
            if record["outcome"] == "ok" and not selected:
                raise RuntimeError("No request-linked kernel coverage")
            groups = defaultdict(list)
            ordinal = defaultdict(int)
            for k in selected:
                stream = k.get("streamId", 0)
                if stream not in streams:
                    streams[stream] = len(streams)
                name = names.get(k.get("shortName"), str(k.get("demangledName")))
                shape = tuple(
                    k.get(s, 1) for s in ("gridX", "gridY", "gridZ", "blockX", "blockY", "blockZ")
                )
                group = (name, shape, streams[stream])
                ordinal[group] += 1
                span = [(k["start"], k["end"])]
                resident = duration(intersect(span, own)) if own and not partitioned else None
                rows.append(
                    dict(
                        run_id=manifest["run_id"],
                        tenant=tenant,
                        condition=manifest["job"]["condition"],
                        round=manifest["job"]["block"],
                        req_id=record["req_id"],
                        input_id=record["tile_id"],
                        kernel=name,
                        shape=shape,
                        stream_role=streams[stream],
                        ordinal=ordinal[group],
                        wall_ms=duration(span),
                        context_resident_ms=resident,
                        off_context_ms=duration(span) - resident if resident is not None else None,
                    )
                )
                groups[name].extend(span)
            all_spans = [(k["start"], k["end"]) for k in selected]
            report["requests"].append(
                dict(
                    tenant=tenant,
                    req_id=record["req_id"],
                    kernel_union_ms=duration(all_spans),
                    kernel_count=len(selected),
                    marker_ms=(end - start) / 1e6,
                    background_context_overlap_ms=(
                        duration(intersect([(start, end)], foreign_slices)) if slices else None
                    ),
                    background_pids=sorted(background),
                    background_owners=sorted(
                        {info["owner"] for info in background.values() if info.get("owner")}
                    ),
                    note="Kernel spans include descheduling; gaps can include CPU and copy work.",
                )
            )
    if checked != set(markers):
        raise RuntimeError("Extra or missing measured request markers")
    with (directory / "kernel_matches.csv").open("w") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    report.update(
        valid=True,
        kernel_launches=len(rows),
        open_context_slices=len(open_slices),
        tables=sorted(tables),
    )
    write(directory / "trace-audit.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(export(args.directory))


if __name__ == "__main__":
    main()
