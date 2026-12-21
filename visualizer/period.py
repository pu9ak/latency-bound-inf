"""Input period and deadline: misses against T, every repeat, D = T apart from fixed D (#17, #43).

    uv run python -m visualizer.period --out DIR [--fixed-d 2.0 ...] <cell dir or folder>...

Reads harness cells (manifest.json, records.jsonl, power.csv, background-*.jsonl): each folder
argument is searched for cells, and the folder a cell sits in names its repeat (rep1, rep2).
Writes DIR/period.json (every number below, per tenant 0 of each cell) and DIR/index.html (a
static page, no server): misses / scheduled frames against the input period T, one line per
repeat, for D = T and, separately, for each fixed D; then each cell's counts and a frame history.

Definitions (as #16): the time origin is the frame's arrival (the feeder's schedule); a frame
misses D when it has no answer or its answer comes more than D after arrival; misses = late +
unanswered; scheduled = every frame the feeder released. Interrupted runs and cells whose
schedule is incomplete are flagged, not dropped.
"""

import argparse
import html
import json
from pathlib import Path

from harness.analysis import (
    InService,
    interruption,
    load_cell,
    neighbour_requests_of,
    service_time_s,
)

SIDE = [
    "#2a78d6",
    "#eb6834",
    "#2e9e6a",
    "#7a5cd6",
]  # repeat 1, 2, ... (the viewer's A/B colours first)


def cells_under(paths: list[Path]) -> list[tuple[str, Path]]:
    out = []
    for p in paths:
        for manifest in sorted(p.rglob("manifest.json")):
            cell = manifest.parent
            out.append((cell.parent.name if cell.parent != p.parent else "rep1", cell))
    return out


def frame_history(records, device, manifest, neighbours) -> list[dict]:
    """Per frame: predecessor, idle before dispatch, wait, service, lateness, clock, SMs,
    neighbour overlap."""
    served = [r for r in records if r.t_last_token is not None]
    in_service = InService(served)
    sms = (manifest.get("tenancy") or {}).get("sms_per_tenant") or (
        manifest.get("device") or {}
    ).get("gpu_sms")
    rows, previous_answer = [], None
    for r in sorted(records, key=lambda r: r.t_arrival):
        sent = r.t_send is not None
        answered = r.t_last_token is not None
        overlap = None
        if neighbours and sent and answered:
            overlap = sum(min(b, r.t_last_token) - max(a, r.t_send) for iv in neighbours.values()
                          for a, b in iv if b > r.t_send and a < r.t_last_token)  # fmt: skip
        rows.append({
            "req_id": r.req_id, "outcome": r.outcome,
            "predecessor_in_service": in_service.at(r.t_arrival),
            "idle_before_dispatch_ms": None if not sent or previous_answer is None
            else round(max(0.0, r.t_send - previous_answer) * 1e3, 1),
            "wait_ms": None if not sent else round((r.t_send - r.t_arrival) * 1e3, 1),
            "service_ms": None if not answered else round((r.t_last_token - r.t_send) * 1e3, 1),
            "lateness_ms": None if not answered else round((r.t_last_token - r.deadline) * 1e3, 1),
            "gpu_clock_at_send_mhz": device.clock_at("gpu", r.t_send)
            if sent and "gpu" in device.clocks_mhz else None,
            "verified_sms": sms,
            "neighbour_overlap_s": (
                None if not neighbours or overlap is None else round(overlap, 3)
            ),
        })  # fmt: skip
        if answered:
            previous_answer = r.t_last_token
    return rows


def verify(records, history: list[dict], d_equals_t: dict) -> dict:
    """The frame history against the harness's own record logic, frame by frame (#43 check):
    wait = RequestRecord.waiting_s, service = report.service_time_s, lateness > 0 exactly when
    RequestRecord.missed, and the D = T miss count = the number of records marked missed."""
    by_id = {r.req_id: r for r in records}
    bad = []
    for row in history:
        r = by_id[row["req_id"]]
        checks = {
            "wait": row["wait_ms"] is None if r.waiting_s is None
            else abs(row["wait_ms"] - r.waiting_s * 1e3) <= 0.1,
            "service": row["service_ms"] is None if service_time_s(r) is None
            else abs(row["service_ms"] - service_time_s(r) * 1e3) <= 0.1,
            "overrun": (row["lateness_ms"] is not None and row["lateness_ms"] > 0) == bool(r.missed)
            or (row["lateness_ms"] is None and r.t_last_token is None and r.missed),
        }  # fmt: skip
        if not all(checks.values()):
            bad.append({"req_id": r.req_id, **{k: v for k, v in checks.items() if not v}})
    harness_misses = sum(bool(r.missed) for r in records)
    ours = d_equals_t["late"] + d_equals_t["unanswered"]
    return {"frames": len(history), "frames_disagreeing": bad,
            "misses_ours": ours, "misses_harness": harness_misses,
            "agree": not bad and ours == harness_misses}  # fmt: skip


def misses_at(records, d_s: float) -> dict:
    late = sum(r.t_last_token is not None and r.t_last_token - r.t_arrival > d_s for r in records)
    unanswered = sum(r.t_last_token is None for r in records)
    return {"d_s": d_s, "scheduled": len(records), "late": late, "unanswered": unanswered,
            "on_time": len(records) - late - unanswered,
            "miss_fraction": (late + unanswered) / len(records) if records else None}  # fmt: skip


def analyse(paths: list[Path], fixed: list[float]) -> list[dict]:
    out = []
    for repeat, cell_dir in cells_under(paths):
        manifest, records, device = load_cell(cell_dir)
        neighbours = neighbour_requests_of(cell_dir)
        busy = {t: [(q["t_send"], q["t_last_token"]) for q in reqs if q.get("t_last_token")]
                for t, reqs in neighbours.items()}  # fmt: skip
        t = manifest["cadence_s"]
        d_cell = manifest.get("deadline_s") or t
        arrivals = sorted(r.t_arrival for r in records)
        measured_t = (
            (arrivals[-1] - arrivals[0]) / (len(arrivals) - 1) if len(arrivals) > 1 else None
        )
        out.append({
            "repeat": repeat, "cell": manifest["cell_id"], "run_dir": str(cell_dir),
            "tenant": 0, "t_s": t, "measured_t_s": measured_t, "deadline_s": d_cell,
            "deadline_origin": "arrival (feeder schedule)",
            "frames_requested": manifest.get("frames_requested"),
            "schedule_complete": len(records) == manifest.get("frames_requested"),
            "interruption": interruption(manifest, records),
            "d_equals_t": misses_at(records, t),
            "fixed_d": [misses_at(records, d) for d in fixed],
            "history": frame_history(records, device, manifest, busy),
        })  # fmt: skip
        out[-1]["verified"] = verify(records, out[-1]["history"], out[-1]["d_equals_t"])
    return out


def chart(cells: list[dict], key: str, title: str, d_label) -> str:
    """One SVG panel: misses / scheduled against T, a line per repeat (inline, no script)."""
    w, h, left, right, top, bottom = 420, 260, 52, 16, 30, 40
    ts = sorted({c["t_s"] for c in cells})
    lo, hi = min(ts), max(ts)
    x = lambda v: left + (v - lo) / ((hi - lo) or 1) * (w - left - right)  # noqa: E731
    y = lambda v: top + (1 - v) * (h - top - bottom)  # noqa: E731
    label = html.escape(title)
    svg = f'<svg viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-label="{label}">'
    parts = [svg,
             f'<text x="{left}" y="18" class="t">{html.escape(title)}</text>']  # fmt: skip
    for v in (0, 0.5, 1):
        parts.append(f'<line x1="{left}" x2="{w - right}" y1="{y(v)}" y2="{y(v)}" class="g"/>'
                     f'<text x="{left - 6}" y="{y(v) + 4}" class="a" '
                     f'text-anchor="end">{v:g}</text>')  # fmt: skip
    for t in ts:
        parts.append(
            f'<text x="{x(t)}" y="{h - bottom + 16}" class="a" text-anchor="middle">{t:g}</text>'
        )
    parts.append(f'<text x="{(left + w - right) / 2}" y="{h - 6}" class="a" text-anchor="middle">'
                 f"input period T (s)</text>")  # fmt: skip
    repeats = sorted({c["repeat"] for c in cells})
    for i, rep in enumerate(repeats):
        pts = sorted(((c["t_s"], c) for c in cells if c["repeat"] == rep), key=lambda x: x[0])
        values = [(t, c, key(c)) for t, c in pts if key(c) and key(c)["miss_fraction"] is not None]
        color = SIDE[i % len(SIDE)]
        if len(values) > 1:
            path = " ".join(f"{'M' if j == 0 else 'L'}{x(t):.1f},{y(m['miss_fraction']):.1f}"
                            for j, (t, _, m) in enumerate(values))  # fmt: skip
            dash = ' stroke-dasharray="5 3"' if i % 2 else ""
            parts.append(f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        for t, c, m in values:
            tip = (f"{rep}, T = {t:g} s, {d_label(c, m)}: {m['late']} late + {m['unanswered']} "
                   f"unanswered of {m['scheduled']} scheduled")  # fmt: skip
            parts.append(f'<circle cx="{x(t):.1f}" cy="{y(m["miss_fraction"]):.1f}" r="4.5" '
                         f'fill="{color}" stroke="var(--panel)" stroke-width="2">'
                         f"<title>{html.escape(tip)}</title></circle>")  # fmt: skip
    parts.append("</svg>")
    legend = " ".join(f'<span class="k" style="--c:{SIDE[i % len(SIDE)]}">{html.escape(r)}</span>'
                      for i, r in enumerate(repeats))  # fmt: skip
    return f"<figure>{''.join(parts)}<figcaption>{legend}</figcaption></figure>"


CSS = """
:root { --panel:#fff; --ink:#1f1f1e; --muted:#6b6a64; --grid:#e4e3de; }
@media (prefers-color-scheme: dark) { :root { --panel:#242422; --ink:#f0efec; --muted:#a9a89f;
  --grid:#34332f; } }
body { font: 14px system-ui; color: var(--ink); background: var(--panel); margin: 24px;
  max-width: 1300px; }
figure { display: inline-block; margin: 0 16px 16px 0; } .t { font-weight: 600;
  fill: var(--ink); }
.a { fill: var(--muted); font-size: 11px; } .g { stroke: var(--grid); }
.k::before { content: ""; display: inline-block; width: 10px; height: 10px;
  border-radius: 50%; background: var(--c); margin: 0 4px 0 10px; }
table { border-collapse: collapse; font-size: 12px; } td, th { padding: 3px 8px;
  border-bottom: 1px solid var(--grid); text-align: right; }
th { color: var(--muted); font-weight: 500; } details { margin: 6px 0;
  } .note { color: var(--muted); max-width: 900px; }
"""


NOTE = (
    "Time origin: each frame's arrival (the feeder's schedule). A frame misses D when it has no "
    "answer or answers more than D after arrival; misses = late + unanswered, over every "
    "scheduled frame. D = T and fixed D are separate panels; every repeat is its own line (hover "
    "a point for its counts). Units: s and ms; clocks MHz."
)
HISTORY_NOTE = (
    "Per frame: the frame in service when it arrived, idle time before dispatch (since the "
    "previous answer), wait (arrival to send), service (send to answer), lateness (answer minus "
    "deadline), GPU clock at send (harness sampler), verified SM count, and time a neighbour was "
    'in service during the frame (known only after the frame completes). "unknown": not '
    "recorded for this cell."
)


def history_block(c: dict) -> str:
    """One cell's frame history as a collapsible table; None values read "unknown"."""
    cols = list(c["history"][0]) if c["history"] else []

    def cell(v) -> str:
        return f"<td>{'unknown' if v is None else html.escape(str(v))}</td>"

    body = "".join("<tr>" + "".join(cell(v) for v in r.values()) + "</tr>" for r in c["history"])
    head = "".join(f"<th>{k}</th>" for k in cols)
    title = f"{c['repeat']} · {c['cell']} · T = {c['t_s']:g} s: frame history"
    return (f"<details><summary>{title} ({len(c['history'])} frames)</summary>"
            f"<table><tr>{head}</tr>{body}</table></details>")  # fmt: skip


def page(cells: list[dict], fixed: list[float]) -> str:
    panels = [chart(cells, lambda c: c["d_equals_t"], "D = T: misses / scheduled",
                    lambda c, m: f"D = T = {m['d_s']:g} s")]  # fmt: skip
    for i, d in enumerate(fixed):
        title = f"fixed D = {d:g} s: misses / scheduled"
        panels.append(chart(cells, lambda c, i=i: c["fixed_d"][i], title,
                            lambda c, m: f"D = {m['d_s']:g} s"))  # fmt: skip
    head = ("<tr><th>repeat</th><th>cell</th><th>T (s)</th><th>measured T (s)</th><th>D</th>"
            "<th>scheduled</th><th>on time</th><th>late</th><th>unanswered</th>"
            "<th>misses / scheduled</th>"
            "<th>schedule</th></tr>")  # fmt: skip
    rows = []
    for c in sorted(cells, key=lambda c: (c["t_s"], c["repeat"])):
        for m in [c["d_equals_t"], *c["fixed_d"]]:
            label = "D = T" if m is c["d_equals_t"] else f"D = {m['d_s']:g} s"
            flag = "complete" if c["schedule_complete"] else "INCOMPLETE"
            v = c["verified"]
            flag += (
                "; history verified"
                if v["agree"]
                else f"; HISTORY DISAGREES ({len(v['frames_disagreeing'])} frames)"
            )
            if c["interruption"]:
                flag += f"; interrupted: {c['interruption']}"
            rows.append(f"<tr><td>{c['repeat']}</td><td>{c['cell']}</td><td>{c['t_s']:g}</td>"
                        f"<td>{(c['measured_t_s'] or 0):.3f}</td><td>{label}</td>"
                        f"<td>{m['scheduled']}</td>"
                        f"<td>{m['on_time']}</td><td>{m['late']}</td><td>{m['unanswered']}</td>"
                        f"<td>{m['miss_fraction']:.3f}</td>"
                        f"<td>{html.escape(flag)}</td></tr>")  # fmt: skip
    history = [history_block(c) for c in sorted(cells, key=lambda c: (c["t_s"], c["repeat"]))]
    return (
        '<!DOCTYPE html><html><head><meta charset="utf-8">'
        f"<title>Input period and deadline</title><style>{CSS}</style></head><body>"
        f'<h2>Input period and deadline (tenant 0)</h2><p class="note">{NOTE}</p>'
        f"{''.join(panels)}<h3>Counts per cell</h3><table>{head}{''.join(rows)}</table>"
        f'<h3>Frame history</h3><p class="note">{HISTORY_NOTE}</p>{"".join(history)}'
        "</body></html>"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fixed-d", type=float, nargs="*", default=[2.0])
    args = parser.parse_args()
    cells = analyse(args.paths, args.fixed_d)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "period.json").write_text(json.dumps(cells, indent=1) + "\n")
    (args.out / "index.html").write_text(page(cells, args.fixed_d))
    for c in sorted(cells, key=lambda c: (c["t_s"], c["repeat"])):
        m = c["d_equals_t"]
        fixed = ", ".join(
            f"D={f['d_s']:g}: {f['late'] + f['unanswered']}/{f['scheduled']}" for f in c["fixed_d"]
        )
        v = c["verified"]
        print(
            f"  frame history against the harness: {'agrees' if v['agree'] else 'DISAGREES'} "
            f"({v['frames']} frames, misses {v['misses_ours']} vs {v['misses_harness']})"
        )
        print(f"{c['repeat']} {c['cell']}: T={c['t_s']:g} s, D=T: {m['late']} late + "
              f"{m['unanswered']} "
              f"unanswered / {m['scheduled']}; {fixed}")  # fmt: skip
    print(f"page: {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
