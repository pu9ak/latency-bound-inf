"""E4: split each traced SmolVLA refill into GPU kernel time and the rest, BM (CPU copies) against BC (CPU arithmetic).

Reads the campaign's Nsight Systems exports (read-only) and writes generated/e4_split.csv (one row per traced refill),
generated/e4_kernels.csv (kernel time per refill by kernel name) and generated/e4_soc.csv (mean SoC DRAM throughput
over the whole capture, % of peak). Request 0 of each start is the priming chunk and is left out.

    nice -n 19 python3 -I figures/e4_split.py
"""
import csv
import json
import re
import sqlite3
import statistics as st
from collections import defaultdict
from pathlib import Path

CAMP = Path("/home/pulak/Desktop/Desktop Archive/Thor/thor-four-experiments-campaign")
GEN = Path(__file__).resolve().parent.parent / "generated"
SOC = {0: "cpu_read", 1: "cpu_write", 2: "gpu_read", 3: "gpu_write", 8: "dram_read", 9: "dram_write"}

rows = [r for r in json.loads((CAMP / "queue.json").read_text())["rows"]
        if r["experiment"] == "4" and r["condition"] in ("BM", "BC") and r["status"] == "complete"]
split, kernels, soc = [], [], []
for r in rows:
    d = CAMP / "attempts" / Path(r["attempts"][-1]["directory"]).name  # queue.json holds the pre-archive paths
    c = sqlite3.connect(f"{(d / 'profile.sqlite').as_uri()}?mode=ro", uri=True)
    names = dict(c.execute("select id, value from StringIds"))
    per = defaultdict(lambda: [0, 0.0])
    refills = 0
    marks = c.execute("select n.start, n.end, coalesce(n.text, s.value) from NVTX_EVENTS n "
                      "left join StringIds s on s.id = n.textId where n.end is not null").fetchall()
    for a, b, text in marks:
        m = re.fullmatch(r"campaign tenant 0 request (\d+)", text or "")
        if not m or m[1] == "0":
            continue
        refills += 1
        union, last = 0, a
        for s, e, n in c.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL "
                                 "where start >= ? and start < ? order by start", (a, b)):
            if e > last:
                union += e - max(s, last)
                last = e
            per[names[n]][0] += 1
            per[names[n]][1] += (e - s) / 1e6
        split.append([r["block"], r["condition"], d.name, m[1], (b - a) / 1e6, union / 1e6])
    kernels += [[r["block"], r["condition"], k, n // refills, ms / refills] for k, (n, ms) in per.items()]
    means = {SOC[i]: v for i, v in c.execute("select metricId, avg(value) from SOC_METRICS group by metricId") if i in SOC}
    soc.append([r["block"], r["condition"], d.name] + [means.get(k) for k in SOC.values()])
    x = [q for q in split if q[2] == d.name]
    print(d.name, r["condition"], "request %.1f ms, GPU kernels %.1f ms" % (st.median(q[4] for q in x), st.median(q[5] for q in x)),
          {k: round(v, 1) for k, v in means.items()},
          "soc span", [round(v / 1e9, 1) for v in c.execute("select min(timestamp), max(timestamp) from SOC_METRICS").fetchone()],
          "marks", [round(min(m[0] for m in marks) / 1e9, 1), round(max(m[1] for m in marks) / 1e9, 1)])
for name, head, data in (("e4_split", ["block", "condition", "attempt", "request", "request_ms", "kernel_union_ms"], split),
                         ("e4_kernels", ["block", "condition", "kernel", "launches", "ms_per_refill"], kernels),
                         ("e4_soc", ["block", "condition", "attempt"] + list(SOC.values()), soc)):
    with (GEN / f"{name}.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(data)
