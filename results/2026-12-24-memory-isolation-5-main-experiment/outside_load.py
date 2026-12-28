"""How much outside CPU memory traffic slows an LLM answer or a camera period, when alone.

Reads the pilot and main runs on the Thor.
uv run python results/2026-12-24-memory-isolation-5-main-experiment/outside_load.py
"""

import csv
import json
from pathlib import Path

import numpy as np

from harness import blocks, isolation

RUNS = Path("/data/projects/pulak/runs/memory-isolation")
LLM_EDGES = [0, 1, 2, 5, 10, 20, 40, 300]  # GB/s
CAMERA_EDGES = [-50, 2, 5, 10, 20, 40, 80, 300]


def usable(arm: str) -> list[Path]:
    steps = [sorted(blocks.runs(RUNS / step).items()) for step in ("g3", "main")]
    latest = [paths[-1] for step in steps for _, paths in step]
    return [p for p in latest if p.name.split("@")[0] == arm]


def traffic(run: Path):
    """The CPU's mean memory traffic between two times, in GB/s."""
    dram = isolation.read_columns(run / "dram.csv")
    t, total = dram["t_monotonic"], dram["cpu_rd_bytes"] + dram["cpu_wr_bytes"]
    return lambda a, b: (np.interp(b, t, total) - np.interp(a, t, total)) / (b - a) / 1e9


def table(title: str, gbps, ms, edges: list[float]) -> None:
    gbps, ms = np.array(gbps), np.array(ms)
    print(f"{title}, n = {len(ms)}")
    for low, high in zip(edges, edges[1:], strict=False):
        mine = ms[(gbps >= low) & (gbps < high)]
        if len(mine):
            print(f"  {low:4}-{high:3} GB/s: n {len(mine):5}"
                  f"  p50 {np.median(mine):6.1f}  p99 {np.percentile(mine, 99):6.1f}")  # fmt: skip


def llm(arm: str) -> None:
    """Token generation only: its times, and those of answers that hardly waited for a core."""
    gbps, ms, waited = [], [], []
    for run in usable(arm):
        rate = traffic(run)
        with (run / "interference.csv").open() as f:
            waits = [(float(r["t"]), float(r["wait_s"] or 0)) for r in csv.DictReader(f)
                     if r["who"] == "ours" and r["name"].startswith("llama_worker")]  # fmt: skip
        for line in (run / "records.jsonl").open():
            answer = json.loads(line)
            stages, end = answer["engine_stages_ms"], answer["t_engine_ready"]
            begin = answer["t_engine_start"]
            gbps.append(rate(begin + stages["prompt"] / 1e3, end))
            ms.append(stages["decode"])
            waited.append(1e3 * sum(w for t, w in waits if begin < t <= end + 1))
    table(f"{arm}: generating, ms", gbps, ms, LLM_EDGES)
    calm = np.array(waited) < 1
    table("  only answers whose CPU thread waited under 1 ms",
          np.array(gbps)[calm], np.array(ms)[calm], LLM_EDGES)  # fmt: skip


def cameras(arm: str) -> None:
    gbps, computing, slowest = [], [], []
    for run in usable(arm):
        rate, frames = traffic(run), isolation.read_columns(run / "cameras.csv")
        ok = frames["outcome"] == "ok"
        release, index = np.unique(frames["t_release"][ok], return_inverse=True)
        seen = rate(release, release + 1 / 30)
        cpu, slow = np.zeros(len(release)), np.zeros(len(release))
        np.add.at(cpu, index, frames["cpu_ms"][ok])
        np.maximum.at(slow, index, (frames["t_done"] - frames["t_release"])[ok] * 1e3)
        keep = release >= release[0] + 10  # after the warm-up
        gbps += list((seen - np.percentile(seen, 10))[keep])  # above our own steady traffic
        computing += list(cpu[keep])
        slowest += list(slow[keep])
    table(f"{arm}: ms per period, slowest stream", gbps, slowest, CAMERA_EDGES)
    table(f"{arm}: CPU ms per period, all streams", gbps, computing, CAMERA_EDGES)


if __name__ == "__main__":
    llm("llama-A2")
    llm("llama-A2-20sm")
    cameras("llama-A1")
