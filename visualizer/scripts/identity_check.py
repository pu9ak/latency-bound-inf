"""Identity check (#17, #43): run identity.cu as two processes under nsys and verify attribution.

    uv run python visualizer/scripts/identity_check.py --out DIR [--drop-marker STEP]

Builds identity.cu, then runs `nsys profile` over two processes of it at once (tags p1, p2: the
same kernel symbols in two processes), each writing a manifest of the launches it made. Then it
reads the trace and checks, per process:

- every expected launch is found exactly once, in that process, on the expected stream, inside
  the NVTX range of its step; no kernel or range is attributed across a process boundary;
- allocation generations: the CUDA memory events show X allocated, freed and (when the
  allocator reused the address) Z allocated at the same address, so step 5's consumer falls in
  the address's second generation;
- with --drop-marker STEP (p1 only): a launch with no marker is "ambiguous" when more than one
  expected launch in its process shares its kernel name and shape. It is never resolved by
  elimination.

Which buffer and offset a launch read is in the manifest; the trace does not record kernel
arguments, so that column is "unknown from the trace". Raw: profile.sqlite, manifests, report.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
from collections import defaultdict
from datetime import datetime
from pathlib import Path

SOURCE = Path(__file__).with_name("identity.cu")
BUILD = Path.home() / ".cache" / "lbi-identity"
NVCC = "/usr/local/cuda/bin/nvcc"
STEPS = {1: "produce", 2: "consume", 3: "consume", 5: "consume"}


def build() -> Path:
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:12]
    binary = BUILD / f"identity-{digest}"
    if not binary.exists():
        BUILD.mkdir(parents=True, exist_ok=True)
        subprocess.run([NVCC, "-O2", "-arch=sm_110", "-o", str(binary), str(SOURCE)], check=True)
    return binary


def pid_of(global_id: int) -> int:
    return (global_id >> 24) & 0xFFFFFF  # nsys serialized GlobalId: process id in bits 24-47


def run(out: Path, drop: int) -> None:
    binary = build()
    p1 = f"{binary} p1" + (f" --drop-marker {drop}" if drop else "")
    script = f"{p1} > {out}/manifest-p1.json & {binary} p2 > {out}/manifest-p2.json & wait"
    env = os.environ | {"DEBUGINFOD_URLS": ""}
    subprocess.run(["nsys", "profile", "--trace=cuda,nvtx", "--cuda-memory-usage=true",
                    "--sample=none", "--cpuctxsw=none", "--force-overwrite=true",
                    f"--output={out}/profile", "bash", "-c", script],
                   check=True, capture_output=True, env=env)  # fmt: skip
    subprocess.run(["nsys", "export", "--type=sqlite", "--force-overwrite=true",
                    f"--output={out}/profile.sqlite", f"{out}/profile.nsys-rep"],
                   check=True, capture_output=True, env=env)  # fmt: skip


def check(out: Path) -> dict:
    db = sqlite3.connect(out / "profile.sqlite")
    manifests = {
        m["pid"]: m for m in (json.loads(p.read_text()) for p in out.glob("manifest-*.json"))
    }
    kernels = db.execute(
        "select k.start, k.end, s.value, k.streamId, k.globalPid, k.gridX*k.gridY*k.gridZ, "
        "k.blockX*k.blockY*k.blockZ from CUPTI_ACTIVITY_KIND_KERNEL k "
        "join StringIds s on s.id = k.shortName order by k.start"
    ).fetchall()
    ranges = defaultdict(list)
    for start, end, text, gtid in db.execute(
        "select n.start, n.end, coalesce(n.text, s.value), n.globalTid from NVTX_EVENTS n "
        "left join StringIds s on s.id = n.textId where n.end is not null"
    ):
        if text and text.startswith("identity "):
            tag, step = text.split()[1], int(text.split()[-1])
            ranges[pid_of(gtid)].append((start, end, tag, step))
    report = {"processes": {}, "cross_process": 0, "pass": True}
    for pid, m in manifests.items():
        mine = [k for k in kernels if pid_of(k[4]) == pid]
        own_ranges = ranges.get(pid, [])
        # a range that names another process's tag would be a crossing
        report["cross_process"] += sum(1 for r in own_ranges if r[2] != m["tag"])
        streams = {}
        rows = []
        for k in mine:
            inside = [r for r in own_ranges if r[0] <= k[0] <= r[1]]
            same_shape = [e for e in m["launches"] if e["kernel"] == k[2]]
            if inside:
                step, how = inside[0][3], "marker"
            elif len(same_shape) == 1:
                step, how = same_shape[0]["step"], "unique name"
            else:
                step, how = (
                    None,
                    f"ambiguous: {len(same_shape)} expected launches share name and shape",
                )
            rows.append({"kernel": k[2], "stream": k[3], "grid": k[5], "block": k[6], "step": step,
                         "matched_by": how, "buffer": "unknown from the trace"})  # fmt: skip
            if step is not None:
                streams.setdefault(
                    next(e["stream"] for e in m["launches"] if e["step"] == step), set()
                ).add(k[3])
        found = defaultdict(int)
        for r in rows:
            if r["step"] is not None:
                found[r["step"]] += 1
        expected = {e["step"] for e in m["launches"]}
        missing = sorted(
            expected - set(found) - ({m["dropped_marker"]} if m["dropped_marker"] else set())
        )
        doubled = sorted(s for s, n in found.items() if n > 1)
        stream_ok = all(len(v) == 1 for v in streams.values()) and len(
            set().union(*streams.values()) if streams else set()) == len(streams)  # fmt: skip
        ambiguous = [r for r in rows if r["step"] is None]
        generations = allocation_generations(db, pid, m)
        ok = (
            not missing
            and not doubled
            and stream_ok
            and generations["step5_in_generation"] in (2, None)
        )
        if m["dropped_marker"]:
            ok = ok and len(ambiguous) == 1
        else:
            ok = ok and not ambiguous
        report["processes"][m["tag"]] = {
            "pid": pid, "kernels": len(mine), "ranges": len(own_ranges), "launches": rows,
            "missing_steps": missing, "steps_found_twice": doubled,
            "streams_consistent": stream_ok, "ambiguous": len(ambiguous),
            "dropped_marker": m["dropped_marker"], "allocation": generations, "pass": ok,
        }  # fmt: skip
        report["pass"] &= ok
    report["pass"] &= report["cross_process"] == 0 and len(manifests) == 2
    return report


def allocation_generations(db: sqlite3.Connection, pid: int, m: dict) -> dict:
    """Generations of X's address from the CUDA memory events; where step 5's launch falls."""
    events = db.execute(
        "select start, address, bytes, memoryOperationType, globalPid "
        "from CUDA_GPU_MEMORY_USAGE_EVENTS order by start"
    ).fetchall()
    ops = dict(db.execute("select id, name from ENUM_CUDA_DEV_MEM_EVENT_OPER"))
    at_x = [(t, "free" if "DEALLOC" in ops[op] else "alloc") for t, addr, size, op, g in events
            if pid_of(g) == pid and addr == m["x"] and size == m["bytes"]]  # fmt: skip
    allocs = [t for t, kind in at_x if kind == "alloc"]
    out = {"x_address_events": [kind for _, kind in at_x], "z_reuses_x": m["z_reuses_x"],
           "step5_in_generation": None}  # fmt: skip
    if m["z_reuses_x"] and len(allocs) == 2:
        k5 = db.execute(
            "select max(k.start) from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s "
            "on s.id = k.shortName where s.value = 'consume' "
            "and ((k.globalPid >> 24) & 16777215) = ?",
            (pid,),
        ).fetchone()[0]
        out["step5_in_generation"] = 2 if k5 > allocs[1] else 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("/data/projects/rohan/runs"))
    parser.add_argument("--drop-marker", type=int, default=0)
    args = parser.parse_args()
    suffix = f"-drop{args.drop_marker}" if args.drop_marker else ""
    out = args.out / f"{datetime.now():%Y%m%d-%H%M%S}-identity{suffix}"
    out.mkdir(parents=True)
    run(out, args.drop_marker)
    report = check(out)
    (out / "identity_report.json").write_text(json.dumps(report, indent=2) + "\n")
    for tag, p in report["processes"].items():
        print(f"{tag} pid {p['pid']}: {p['kernels']} kernels, {p['ranges']} marker ranges, missing "
              f"{p['missing_steps']}, twice {p['steps_found_twice']}, streams consistent "
              f"{p['streams_consistent']}, ambiguous {p['ambiguous']}, X address "
              f"{p['allocation']['x_address_events']} (reused: {p['allocation']['z_reuses_x']}, "
              f"step 5 in generation {p['allocation']['step5_in_generation']}): "
              f"{'PASS' if p['pass'] else 'FAIL'}")  # fmt: skip
    print(
        f"records across processes: {report['cross_process']}; overall "
        f"{'PASS' if report['pass'] else 'FAIL'}; {out}"
    )


if __name__ == "__main__":
    main()
