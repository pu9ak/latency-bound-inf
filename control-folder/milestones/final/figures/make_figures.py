"""Regenerate every figure and generated table of the COMS 6998 final paper from raw data.

Run on the Thor, from anywhere:
    /home/pulak/Desktop/latency-bound-inf/.venv/bin/python -I \
        /home/pulak/Desktop/latency-bound-inf/control-folder/milestones/final/figures/make_figures.py

Inputs are the raw tables in the latency-bound-inf results folders (requests.csv, one row per
request) and the Frameglass bundles (bundle.json, one row per kernel and per GPU time slice).
Nothing here reads a stored statistic: every median, fit and count is computed below, printed,
and written to generated/numbers.tex so the text can be checked against the data.

Figures start from harness/paper_style.py and override it here, for this paper only, to match the Fence paper:
Okabe-Ito colours, boxed axes, black-edged bars, dashed horizontal grid, legend on top, italic (a) (b) titles
under the panels. Green = the measured tenant or its control, orange = perturbed or slowed, lavender = GPU
neighbours, salmon = CPU programs, vermilion dashes = the deadline.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path("/home/pulak/Desktop/latency-bound-inf")
OUT = Path(__file__).resolve().parent
GEN = OUT.parent / "generated"
sys.path.insert(0, str(REPO))
from harness import paper_style as ps  # noqa: E402

# ---- Fence look (this paper only; the shared harness/paper_style.py is unchanged)
ps.BLUE, ps.ORANGE, ps.CONTEXT, ps.HATCH = "#009E73", "#E69F00", "#CDC8F5", None
BLUE2, VERM, SKY = "#0072B2", "#D55E00", "#56B4E9"
MINT, SALMON, LAV = "#9FE0CB", "#F5C3B0", "#CDC8F5"  # schematic fills
MINT_E, SALMON_E, LAV_E = "#007F5C", "#B5563C", "#5A4FC0"  # and their edges
ps.DEADLINE_LS = (0, (4, 2))
_base_apply = ps.apply


def _apply() -> None:
    _base_apply()
    plt.rcParams.update({"axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": "black",
                         "axes.linewidth": 0.8, "grid.linestyle": (0, (4, 2)), "grid.color": "#c8c8c8",
                         "grid.linewidth": 0.5})


def _panel_title(ax, letter: str, text: str) -> None:
    """'(a) Decode throughput' in italics under the panel, as in Fence."""
    ax.annotate(f"({letter}) {text}", xy=(0.5, 0), xycoords="axes fraction", xytext=(0, -31),
                textcoords="offset points", ha="center", va="top", fontsize=ps.F_TITLE - 0.3, style="italic")


def _swatch(fc: str, hatch: str | None = None, ec: str = "black"):
    return plt.Rectangle((0, 0), 1, 1, fc=fc, ec=ec, lw=0.6, hatch=hatch)


ps.apply, ps.panel_title, ps.swatch = _apply, _panel_title, _swatch

R = REPO / "results"
S4 = R / "2026-12-05-s4-partition-size"
S1 = R / "2026-12-05-s1-neighbour-load"
S2 = R / "2026-12-05-s2-period"
AB = R / "2026-12-10-build-ab-20sm"
IDLE = R / "2026-12-19-smolvla-idle-gap"
SHARE = R / "2026-12-17-frameglass-gpu-sharing/captures"
LAB = R / "2026-12-20-lab-fa-l2-timeslice/result.json"
MEM = R / "2026-12-19-memory-e5-e6-overhead/command-output"  # outputs of the Frameglass scripts
# Matched runs (E1-E3): the timing rows of thor-four-experiments-campaign/analysis/requests.csv, frozen 2026-12-20.
# That file also holds the traced (nsys) requests, which are slower and must not be mixed in.
CAMP = OUT.parent / "data/matched_runs_requests.csv"
# SmolVLA sharing runs (S0 one policy, S2 two time-sliced, M0 one on 10 SMs, M2 two on 10 SMs each), frozen copy.
SHARING = OUT.parent / "data/smolvla_sharing_requests.csv"
PILOT = OUT.parent / "cpu-check/pilot"  # 16-group pilot: CPU load x second policy, target fixed on 10 SMs

NUM: dict[str, str] = {}  # macro name -> value, written to generated/numbers.tex


def num(name: str, value, fmt: str = "{:.1f}") -> None:
    text = fmt.format(value) if not isinstance(value, str) else value
    NUM[name] = text
    print(f"  {name:32s} {text}")


# ---------------------------------------------------------------- raw tables
def cells(folder: Path) -> dict[str, dict]:
    return {row["cell"]: row for row in csv.DictReader((folder / "cells.csv").open())}


def requests(folder: Path, tenant: int = 0) -> dict[str, list[dict]]:
    by_cell = defaultdict(list)
    for row in csv.DictReader((folder / "requests.csv").open()):
        if int(row["tenant"]) == tenant:
            by_cell[row["cell"]].append(row)
    return by_cell


def frame_s(row: dict) -> float | None:
    """Arrival to answer, seconds; None if the frame was never answered (overwritten, error)."""
    if row["outcome"] != "ok" or not row["t_last_token"]:
        return None
    return float(row["t_last_token"]) - float(row["t_arrival"])


def by_id(folder: Path) -> dict[str, list[dict]]:
    """Tenant-0 records keyed by cell_id (the cell name without its timestamp)."""
    meta = cells(folder)
    out = defaultdict(list)
    for cell, rows in requests(folder).items():
        out[meta[cell]["cell_id"]].extend(rows)
    return out


def misses(rows: list[dict], deadline: float) -> int:
    return sum(1 for r in rows if (f := frame_s(r)) is None or f > deadline)


def p(rows: list[dict], q: float) -> float:
    return float(np.percentile([f for r in rows if (f := frame_s(r)) is not None], q))


# ---------------------------------------------------------------- Fig 2: capacity model
def fig_capacity() -> tuple[float, float]:
    print("S4 capacity model (12-SM boot):")
    s4 = by_id(S4)
    one = {"s4-n1-alone": 12, "s4-n1-12sm": 12, "s4-n1-10sm": 10, "s4-n1-6sm": 6, "s4-n1-4sm": 4}
    n = np.array([one[c] for c in one], float)
    t = np.array([p(s4[c], 50) * 1000 for c in one])  # ms
    X = np.column_stack([np.ones_like(n), 1 / n])
    coef, res, *_ = np.linalg.lstsq(X, t, rcond=None)
    a, b = coef
    resid = t - X @ coef
    sigma2 = (resid @ resid) / (len(t) - 2)
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X)))
    num("fitA", a)
    num("fitAse", se[0])
    num("fitB", b, "{:,.0f}")
    num("fitBse", se[1], "{:.0f}")
    num("fitMaxResid", np.abs(resid).max())
    for c in one:
        num("pfifty" + c.replace("s4-n1-", "").replace("-", ""), p(s4[c], 50), "{:.2f}")

    # Held out: the 20-SM boot, old build, two cells (2026-12-10), never used in the fit.
    ab = by_id(AB)
    old = ab["ab-old-T5"]  # both old-build cells share the cell_id
    new = ab["ab-new-T5"]
    pred20 = a + b / 20
    meas20 = p(old, 50) * 1000
    num("heldPred", pred20, "{:.0f}")
    num("heldMeas", meas20, "{:.1f}")
    num("heldErr", 100 * (meas20 - pred20) / pred20, "{:+.1f}")
    num("abOldPfifty", meas20, "{:.0f}")
    num("abNewPfifty", p(new, 50) * 1000, "{:.0f}")
    num("abSpeedup", p(old, 50) / p(new, 50), "{:.2f}")
    # Time-slicing as fair sharing: three busy tenants on 20 SMs ~ 3 t(20) vs a 6-SM partition t(6).
    num("tsTwentyPred", 3 * pred20 / 1000, "{:.2f}")
    num("sixPred", (a + b / 6) / 1000, "{:.2f}")
    num("tsTwelvePred", 3 * (a + b / 12) / 1000, "{:.2f}")

    # Admission rule n >= b / (D - a), 2-SM chunks.
    for D in (3.0, 4.5, 5.0, 6.0):
        need = b / (D * 1000 - a)
        chunks = int(np.ceil(need / 2) * 2)
        key = str(D).replace(".", "p")
        num(f"need{key}", need, "{:.1f}")
        num(f"chunks{key}", chunks, "{:d}")

    # Three-tenant cells: misses at several D.
    three = [
        ("s4-n1-alone", "alone, 12 SMs"),
        ("s4-n3-6-4-2-busy", "MPS [6,4,2], busy"),
        ("s4-n3-4-4-4-busy", "MPS [4,4,4], busy"),
        ("s4-n3-timeslice-busy", "time-sliced, busy"),
    ]
    for c, _ in three:
        k = c.replace("s4-n3-", "").replace("s4-n1-", "").replace("-", "")
        for D in (3, 5, 7):
            num(f"miss{k}D{D}", misses(s4[c], D), "{:d}")
        num(f"pfifty{k}", p(s4[c], 50), "{:.2f}")
        num(f"pnn{k}", p(s4[c], 99), "{:.2f}")
    num("pfifty642idle", p(s4["s4-n3-6-4-2-idle"], 50), "{:.2f}")
    num("pnn642idle", p(s4["s4-n3-6-4-2-idle"], 99), "{:.2f}")

    ps.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(ps.WIDTH_IN, 2.2))
    grid = np.linspace(3.5, 21, 200)
    ax1.plot(grid, (a + b / grid) / 1000, color=ps.INK, lw=ps.LW, label=r"fit $t(n)=a+b/n$")
    ax1.scatter(n, t / 1000, s=20, facecolor=ps.BLUE, edgecolor="black", lw=0.5, zorder=3, label="12-SM boot, fitted")
    ax1.scatter([20], [meas20 / 1000], s=26, marker="s", facecolor=ps.ORANGE, edgecolor="black", lw=0.5, zorder=3,
                label="20-SM boot, held out")
    ax1.scatter([20], [p(new, 50)], s=22, marker="D", facecolor=BLUE2, edgecolor="black", lw=0.5,
                zorder=3, label="20 SMs, newer build")
    ax1.set_xlabel("SMs given to the classifier (MPS partition)")
    ax1.set_ylabel("frame time p50 (s)")
    ax1.set_xticks([4, 6, 10, 12, 20])
    ax1.set_ylim(0, 7.2)
    ax1.grid(True, axis="y")
    ps.panel_title(ax1, "a", "One tenant: frame time against its SMs")
    ax1.legend(loc="upper right", fontsize=ps.F_SMALL, handlelength=1.6)

    Ds = np.linspace(0, 10, 501)
    styles = ["black", ps.BLUE, BLUE2, ps.ORANGE]
    dashes = [(0, (1.5, 1.5)), "-", (0, (4, 2)), "-"]
    for (c, label), col, ls in zip(three, styles, dashes):
        rows = s4[c]
        ax2.plot(Ds, [misses(rows, D) / len(rows) for D in Ds], color=col, ls=ls, lw=1.5, label=label)
    ax2.axvline(5, color=VERM, ls=ps.DEADLINE_LS, lw=1.0)
    ax2.text(5.1, 0.5, "$D$ = 5 s", fontsize=ps.F_SMALL, color=VERM)
    ax2.set_xlabel("deadline $D$ (s)")
    ax2.set_ylabel("share of frames that miss $D$")
    ax2.set_xlim(0, 10)
    ax2.grid(True, axis="y")
    ps.panel_title(ax2, "b", "Three tenants on 12 SMs: misses against $D$")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, fontsize=ps.F_SMALL, handlelength=1.8,
               columnspacing=0.8, handletextpad=0.4)
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.27)
    ps.save(fig, OUT / "fig_capacity")
    plt.close(fig)
    return a, b


# ---------------------------------------------------------------- Fig 3: Frameglass GPU ownership
def load_bundle(name: str) -> dict:
    return json.loads((SHARE / name / "bundle.json").read_text())


def kernel_spans(bundle: dict, frame: int) -> list[tuple[float, float, int]]:
    k = bundle["kernels"]
    return [(s / 1000, d / 1000, st) for f, s, d, st in zip(k["frame"], k["start_us"], k["dur_us"], k["stream"])
            if f == frame]


def merge(spans: list[tuple[float, float]], gap: float) -> list[tuple[float, float]]:
    """Union of [start, start+dur) intervals, bridging gaps shorter than `gap` ms (for drawing)."""
    out = []
    for s, d in sorted(spans):
        if out and s <= out[-1][0] + out[-1][1] + gap:
            out[-1] = (out[-1][0], max(out[-1][0] + out[-1][1], s + d) - out[-1][0])
        else:
            out.append((s, d))
    return out


def fig_frameglass() -> None:
    print("Frameglass GPU sharing (20-SM boot, frame 1):")
    A = load_bundle("20261217-010105-fg-6sm-busy")
    B = load_bundle("20261217-010301-fg-timeslice-busy")
    frame = 1
    fa = A["frames"][frame]
    fb = B["frames"][frame]
    num("fgAframe", fa["client_latency_ms"], "{:.0f}")
    num("fgBframe", fb["client_latency_ms"], "{:.0f}")
    owners = B["gpu_slices"]["owners"]
    t0 = next(i for i, o in enumerate(owners) if o["tenant0"])
    slices = [r for r in B["gpu_slices"]["rows"] if r[0] == frame]
    mine = sum(r[2] for r in slices if r[3] == t0) / 1000
    others = sum(r[2] for r in slices if r[3] != t0) / 1000
    turn = np.median([r[2] for r in slices]) / 1000
    num("fgBmine", mine, "{:.0f}")
    num("fgBothers", others, "{:.0f}")
    num("fgBturn", turn, "{:.1f}")
    num("fgBslices", sum(1 for r in slices if r[3] == t0), "{:d}")
    for nm, bun in (("A", A), ("B", B)):
        fr = bun["frames"][frame]
        num(f"fg{nm}vision", fr["by_stream_ms"]["vision encoder"], "{:.0f}")
        num(f"fg{nm}attn", fr["by_family_ms"]["attention"], "{:.0f}")

    ps.apply()
    fig = plt.figure(figsize=(ps.WIDTH_IN, 2.35))
    gs = fig.add_gridspec(2, 2, width_ratios=[2.3, 1], height_ratios=[1, 1], hspace=1.5, wspace=0.2)
    axA = fig.add_subplot(gs[0, 0])
    axB = fig.add_subplot(gs[1, 0], sharex=axA)
    axZ = fig.add_subplot(gs[:, 1])

    def lanes(ax, bundle, frame, with_slices):
        spans = kernel_spans(bundle, frame)
        names = {int(k): v for k, v in bundle["streams"].items()}
        y = {"vision encoder": 1.0, "language model": 0.0}
        for stream_id, label in names.items():
            ivs = merge([(s, d) for s, d, st in spans if st == stream_id], gap=0.5)
            ax.broken_barh([(s / 1000, d / 1000) for s, d in ivs], (y[label] - 0.35, 0.7), color=ps.BLUE, lw=0)
        ticks = [1.0, 0.0]
        labels = ["vision enc.", "language"]
        if with_slices:
            rows = [r for r in bundle["gpu_slices"]["rows"] if r[0] == frame]
            other = [(r[1] / 1e6, r[2] / 1e6) for r in rows if r[3] != t0]
            ax.broken_barh(other, (-1.35, 0.7), color=LAV_E, lw=0)
            ticks.append(-1.0)
            labels.append("B and C")
        ax.set_yticks(ticks, labels)
        ax.tick_params(axis="y", length=0)

    lanes(axA, A, frame, False)
    lanes(axB, B, frame, True)
    for ax in (axA, axB):
        ax.axvline(4.5, color=VERM, ls=ps.DEADLINE_LS, lw=1.0)
        ax.set_xlim(0, 4.8)
    axA.set_ylim(-0.6, 1.6)
    axB.set_ylim(-1.6, 1.6)
    axB.set_xlabel("time since request send (s)")
    ps.panel_title(axA, "a", f"MPS partition: program A on 6 of 20 SMs ({fa['client_latency_ms'] / 1000:.2f} s)")
    ps.panel_title(axB, "b", f"Time-slicing: A, B and C on 20 SMs ({fb['client_latency_ms'] / 1000:.2f} s)")
    axA.text(4.54, 1.15, "$D$", fontsize=ps.F_SMALL, color=VERM)
    axA.set_xlabel("time since request send (s)")

    # (c) zoom: 30 ms of time-slicing, who holds the GPU.
    rows = [r for r in B["gpu_slices"]["rows"] if r[0] == frame]
    lo, hi = 1000.0, 1030.0  # ms into the frame, inside the vision encoder
    for r in rows:
        s, d = r[1] / 1000, r[2] / 1000
        if s + d < lo or s > hi:
            continue
        owner = r[3]
        yy = 2 if owner == t0 else (1 if owner == (t0 + 1) % 3 else 0)
        axZ.broken_barh([(s - lo, d)], (yy - 0.35, 0.7), fc=ps.BLUE if owner == t0 else ps.CONTEXT, ec="black", lw=0.4)
    axZ.set_yticks([2, 1, 0], ["program A", "program B", "program C"])
    axZ.tick_params(axis="y", length=0)
    axZ.set_xlim(0, hi - lo)
    axZ.set_xlabel("ms (from 1.00 s into frame b)")
    ps.panel_title(axZ, "c", "30 ms of (b): who holds the GPU")
    fig.subplots_adjust(left=0.1, right=0.99, top=0.98, bottom=0.225)
    ps.save(fig, OUT / "fig_frameglass_sharing")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 4: Frameglass breakdown of one frame
def fig_breakdown() -> None:
    print("Frameglass breakdown (alone on 6 SMs, clocks pinned, frame 2):")
    bun = json.loads((SHARE / "20261219-002803-fg-6sm-idle-pinned" / "bundle.json").read_text())
    frame = 2
    k = bun["kernels"]
    streams = {int(s): v for s, v in bun["streams"].items()}
    dur = Counter()
    for f, d, nm, st in zip(k["frame"], k["dur_us"], k["name"], k["stream"]):
        if f == frame:
            info = bun["names"][nm]
            dur[(streams[st], info["family"], info["short"])] += d / 1e6
    total = sum(dur.values())
    vis = sum(v for (s, _, _), v in dur.items() if s == "vision encoder")
    fa = sum(v for (_, _, n), v in dur.items() if n == "flash_attn_tile")
    lang = sum(v for (s, _, _), v in dur.items() if s == "language model")
    mmq = sum(v for (s, _, n), v in dur.items() if s == "language model" and n.startswith("mul_mat_q"))
    num("bdTotal", total, "{:.2f}")
    num("bdVision", vis, "{:.2f}")
    num("bdVisionPct", 100 * vis / total, "{:.0f}")
    num("bdFlash", fa, "{:.2f}")
    num("bdFlashPct", 100 * fa / total, "{:.0f}")
    num("bdLang", lang, "{:.2f}")
    num("bdMmqPct", 100 * mmq / lang if lang else 0, "{:.0f}")

    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 1.55))
    levels = [
        [("frame", total)],
        sorted(((s, v) for s, v in Counter({s: sum(v for (ss, _, _), v in dur.items() if ss == s)
                                             for s in streams.values()}).items()), key=lambda x: -x[1]),
    ]
    # level 2: family within stream, level 3: kernel within family, ordered as level 1
    order = [s for s, _ in levels[1]]
    fam = []
    ker = []
    for s in order:
        fams = Counter()
        for (ss, f, n), v in dur.items():
            if ss == s:
                fams[f] += v
        for f, v in fams.most_common():
            fam.append(((s, f), v))
            kers = Counter({n: vv for (ss, ff, n), vv in dur.items() if ss == s and ff == f})
            for n, vv in kers.most_common():
                ker.append(((s, f, n), vv))

    def row(y, items, label_of, hot):
        x = 0.0
        for key, v in items:
            on_path = hot(key)
            ax.barh(y, v, left=x, height=0.82, color=ps.BLUE if on_path else ps.CONTEXT, ec="black", lw=0.5)
            lab = label_of(key, v)
            if lab and v > 0.2 * total:
                ax.text(x + v / 2, y, lab, ha="center", va="center", color="white", fontsize=ps.F_SMALL)
            x += v

    row(3, levels[0], lambda k, v: f"one frame, {v:.2f} s", lambda k: True)
    row(2, levels[1], lambda k, v: f"{k} {v:.2f} s", lambda k: k == "vision encoder")
    row(1, fam, lambda k, v: f"{k[1]} {v:.2f} s", lambda k: k == ("vision encoder", "attention"))
    row(0, ker, lambda k, v: f"{k[2]} {v:.2f} s".replace("_", r"\_") if False else f"{k[2]} {v:.2f} s",
        lambda k: k[2] == "flash_attn_tile")
    ax.set_yticks([3, 2, 1, 0], ["frame", "stream", "family", "kernel"])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, total)
    ax.set_xlabel("summed kernel time (s)")
    fig.tight_layout()
    ps.save(fig, OUT / "fig_breakdown")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 5: input period (S2)
def fig_period() -> None:
    print("S2 input period (alone, 12 SMs, D = T):")
    meta = cells(S2)
    rows = requests(S2)
    data = []
    for cell, rs in rows.items():
        T = float(meta[cell]["cadence_s"])
        ok = sum(1 for r in rs if (f := frame_s(r)) is not None and f <= T)
        late = sum(1 for r in rs if (f := frame_s(r)) is not None and f > T)
        over = sum(1 for r in rs if r["outcome"] == "overwritten")
        other = len(rs) - ok - late - over
        data.append((T, ok, late, over, other))
        key = str(T).replace(".", "p")
        num(f"stwoOk{key}", ok, "{:d}")
        num(f"stwoLate{key}", late, "{:d}")
        num(f"stwoOver{key}", over, "{:d}")
    data.sort(reverse=True)
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 1.6))
    labels = [f"{T:g}" for T, *_ in data]
    x = np.arange(len(data))
    ok = np.array([d[1] for d in data])
    late = np.array([d[2] for d in data])
    over = np.array([d[3] for d in data])
    ax.bar(x, ok, color=ps.BLUE, width=0.62, label="on time")
    ax.bar(x, late, bottom=ok, color=ps.ORANGE, hatch=ps.HATCH, ec="white", lw=0, width=0.62, label="answered late")
    ax.bar(x, over, bottom=ok + late, color="white", ec=ps.ORANGE, hatch="xxx", lw=ps.LW, width=0.62,
           label="overwritten, never run")
    ax.set_xticks(x, labels)
    ax.set_xlabel("frame period $T$ (s), $D = T$")
    ax.set_ylabel("frames (of 60)")
    ax.set_ylim(0, 60)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.38), ncol=3, fontsize=ps.F_SMALL, handlelength=1.2,
              columnspacing=0.8)
    ax.grid(True, axis="y")
    fig.tight_layout()
    ps.save(fig, OUT / "fig_period")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 6: ablations
def fig_ablations() -> None:
    print("Ablations:")
    ab = by_id(AB)
    old = sorted(f for r in ab["ab-old-T5"] if (f := frame_s(r)) is not None)
    new = sorted(f for r in ab["ab-new-T5"] if (f := frame_s(r)) is not None)
    num("abNold", len(old), "{:d}")
    num("abNnew", len(new), "{:d}")

    # SmolVLA idle gap: initial + confirmation sets, latency = engine_ms (as in the result README).
    reqs = []
    for path in (IDLE / "request-metrics.csv", IDLE / "confirmation" / "request-metrics.csv"):
        reqs += list(csv.DictReader(path.open()))
    groups = defaultdict(list)
    for r in reqs:
        groups[(r["regime"], r["cadence"])].append(float(r["engine_ms"]))
    for (reg, cad), v in sorted(groups.items()):
        key = f"{reg}{cad.replace('-', '')}"
        num(f"idle{key}N", len(v), "{:d}")
        num(f"idle{key}Pfifty", np.median(v), "{:.1f}")
        num(f"idle{key}Pnn", np.percentile(v, 99), "{:.1f}")

    lab = json.loads(LAB.read_text())
    for cond, v in lab["means"].items():
        num("lab" + cond.replace("-", "").replace("control", "ctl"), v, "{:.1f}")

    ps.apply()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(ps.WIDTH_IN, 2.0), gridspec_kw={"width_ratios": [0.8, 1.15, 1.05]})

    def bar(ax, x, v, col, fmt="{:.0f}", width=0.62):
        """Median bar from zero with a p1-p99 whisker and the median printed above the whisker."""
        hi = np.percentile(v, 99)
        ax.bar(x, np.median(v), width=width, color=col, ec="black", lw=0.6)
        ax.plot([x, x], [np.percentile(v, 1), hi], color="black", lw=1.0)
        ax.text(x, hi + ax.get_ylim()[1] * 0.015, fmt.format(np.median(v)), ha="center", va="bottom", fontsize=ps.F_TEXT)

    # (a) which GPU units run the attention kernel
    a1.set_ylim(0, 1.95)
    bar(a1, 0, old, ps.ORANGE, "{:.2f}")
    bar(a1, 1, new, ps.BLUE, "{:.2f}")
    a1.set_xticks([0, 1], ["general\ncores", "tensor\ncores"])
    a1.set_xlim(-0.6, 1.6)
    a1.set_ylabel("Gemma frame time (s)")
    a1.grid(True, axis="y")
    ps.panel_title(a1, "a", "Where attention runs")

    # (b) idle gaps, clocks free or pinned
    a2.set_ylim(0, 345)
    for (reg, cad), x in zip([("default", "back-to-back"), ("default", "one-hz"), ("pinned", "back-to-back"),
                              ("pinned", "one-hz")], [0, 0.72, 2.0, 2.72]):
        bar(a2, x, groups[(reg, cad)], ps.ORANGE if cad == "one-hz" else ps.BLUE)
    a2.set_xticks([0.36, 2.36], ["clocks may drop\n(default)", "clocks pinned"])
    a2.set_ylabel("SmolVLA time (ms)")
    a2.grid(True, axis="y")
    a2.legend([ps.swatch(ps.BLUE), ps.swatch(ps.ORANGE)], ["requests back to back", "one request per second"],
              loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=ps.F_SMALL, handlelength=1.0,
              columnspacing=0.8, handletextpad=0.4)
    ps.panel_title(a2, "b", "Idle gaps between requests")

    # (c) L2 misses, from zero, by what programs B and C do in their turns
    conds = [("control-idle", "nothing", ps.BLUE), ("control-compute", "arithmetic", ps.CONTEXT),
             ("treatment", "run Gemma", ps.ORANGE)]
    a3.set_ylim(0, 12)
    for i, (cond, label, col) in enumerate(conds):
        vals = [100 - r["value"] for r in lab["values"][cond]]
        a3.bar(i, np.mean(vals), width=0.62, color=col, ec="black", lw=0.6)
        a3.scatter([i] * len(vals), vals, s=9, color="black", zorder=3)
        a3.text(i, max(vals) + 0.35, f"{np.mean(vals):.1f}", ha="center", va="bottom", fontsize=ps.F_TEXT)
        num("labMiss" + cond.replace("-", "").replace("control", "ctl"), np.mean(vals), "{:.1f}")
    a3.set_xticks(range(3), [c[1] for c in conds])
    a3.set_xlabel("what programs B and C do in their turns", labelpad=2)
    a3.set_ylabel("A's attention reads\nthat miss the L2 (%)")
    a3.grid(True, axis="y")
    ps.panel_title(a3, "c", "Neighbours evict A's data")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.29)
    ps.save(fig, OUT / "fig_ablations")
    plt.close(fig)


# ---------------------------------------------------------------- budget
def budget() -> None:
    print("Budget (wall time of collected Stack A cells):")
    total = 0.0
    from datetime import datetime

    for folder in sorted(R.glob("2026-1*")):
        f = folder / "cells.csv"
        if not f.exists():
            continue
        for row in csv.DictReader(f.open()):
            if row.get("wall_start") and row.get("wall_end"):
                s = datetime.fromisoformat(row["wall_start"])
                e = datetime.fromisoformat(row["wall_end"])
                total += (e - s).total_seconds()
    num("cellHours", total / 3600, "{:.1f}")
    n_req = 0
    for folder in sorted(R.glob("2026-1*")):
        f = folder / "requests.csv"
        if f.exists():
            n_req += sum(1 for _ in csv.DictReader(f.open()))
    num("nRequests", n_req, "{:,d}")


# ---------------------------------------------------------------- S1 table numbers
def s1_numbers() -> None:
    print("S1 neighbour load (12-SM boot, T = 10 s):")
    for cid, rows in sorted(by_id(S1).items()):
        k = cid.replace("s1-n3-", "").replace("s1-n1-", "").replace("-", "")
        num(f"sone{k}Pfifty", p(rows, 50), "{:.2f}")
        num(f"sone{k}Pnn", p(rows, 99), "{:.2f}")
        num(f"sone{k}MissDThree", misses(rows, 3), "{:d}")
        num(f"sone{k}MissDTen", misses(rows, 10), "{:d}")
        num(f"sone{k}N", len(rows), "{:d}")


# ---------------------------------------------------------------- Fig 1: the four ways to run three tenants
def fig_concept() -> None:
    """SMs (vertical) against time (horizontal), drawn to scale from the measured S4 medians."""
    s4 = by_id(S4)
    t_alone = p(s4["s4-n1-alone"], 50)
    t_ts = p(s4["s4-n3-timeslice-busy"], 50)
    t_444 = p(s4["s4-n3-4-4-4-busy"], 50)
    t_642 = p(s4["s4-n3-6-4-2-busy"], 50)
    D = 5.0
    ps.apply()
    fig, axes = plt.subplots(1, 4, figsize=(ps.WIDTH_IN, 1.55), sharey=True)
    xmax = 8.0

    def box(ax, x, y, w, h, tenant0, hatch=None):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=ps.BLUE if tenant0 else ps.CONTEXT, ec="white", lw=0.5,
                                   hatch=hatch))

    # (a) alone
    ax = axes[0]
    box(ax, 0, 0, t_alone, 12, True)
    # (b) time-slicing: turns drawn 0.25 s wide (real turns are about 2 ms)
    ax = axes[1]
    x, k = 0.0, 0
    while x < xmax - 1e-9:
        if x >= t_ts and k % 3 == 0:
            x += 0.25
            k += 1
            continue
        w = min(0.25, t_ts - x) if k % 3 == 0 else min(0.25, xmax - x)
        box(ax, x, 0, w, 12, k % 3 == 0)
        x += 0.25
        k += 1
    # (c) equal MPS partitions [4,4,4]
    ax = axes[2]
    box(ax, 0, 8, t_444, 4, True)
    box(ax, 0, 4, xmax, 4, False)
    box(ax, 0, 0, xmax, 4, False)
    # (d) deadline-sized [6,4,2]
    ax = axes[3]
    box(ax, 0, 6, t_642, 6, True)
    box(ax, 0, 2, xmax, 4, False)
    box(ax, 0, 0, xmax, 2, False)
    titles = [("a", "Alone"), ("b", "Time-slicing"), ("c", "Equal MPS [4,4,4]"), ("d", "Sized MPS [6,4,2]")]
    ends = [t_alone, t_ts, t_444, t_642]
    for ax, (letter, title), end in zip(axes, titles, ends):
        ax.set_xlim(0, xmax)
        ax.set_ylim(0, 15.5)
        ax.axvline(D, color=ps.INK, ls=ps.DEADLINE_LS, lw=ps.LW)
        verdict = "meets $D$" if end <= D else "misses $D$"
        ax.text(xmax - 0.1, 15.4, f"{end:.2f} s, {verdict}", ha="right", va="top", fontsize=ps.F_SMALL,
                color=ps.INK, bbox=dict(fc="white", ec="none", pad=0.6))
        ax.set_xticks([0, 2, 4, 6, 8])
        ax.set_xlabel("time (s)")
        ps.panel_title(ax, letter, title)
    axes[0].set_ylabel("SMs")
    axes[0].set_yticks([0, 4, 8, 12])
    fig.legend([ps.swatch(ps.BLUE), ps.swatch(ps.CONTEXT)], ["classifier (measured)", "busy neighbours"],
               loc="lower center", ncol=2, fontsize=ps.F_SMALL, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    ps.save(fig, OUT / "fig_concept")
    plt.close(fig)


def campaign() -> dict[tuple[str, str], dict[tuple[str, str], float]]:
    """Matched runs: (condition, tenant) -> {(start, request): engine_ms}. SmolVLA's priming request 0 is left out."""
    out = defaultdict(dict)
    for r in csv.DictReader(CAMP.open()):
        assert r["mode"] == "timing"
        if r["error"] or r["outcome"] != "ok" or (r["condition"].startswith("B") and r["req_id"] == "0"):
            continue
        out[(r["condition"], r["tenant"])][(r["block"], r["req_id"])] = float(r["engine_ms"])
    return out


def matched(camp, treat: str, ctrl: str, tenant: str = "0") -> tuple[float, int, int, float, float]:
    """The planned estimate: ratio of each input to the same input in the control, median within a start, median over starts."""
    t, c = camp[(treat, tenant)], camp[(ctrl, tenant)]
    per = defaultdict(list)
    for key in t.keys() & c.keys():
        per[key[0]].append(t[key] / c[key])
    r = [float(np.median(v)) for v in per.values()]
    return float(np.median(r)), sum(x > 1 for x in r), len(r), min(r), max(r)


def sharing() -> dict[tuple[str, str], dict[tuple[str, str], float]]:
    """SmolVLA sharing runs in campaign()'s layout."""
    out = defaultdict(dict)
    for r in csv.DictReader(SHARING.open()):
        if r["req_id"] != "0":
            out[(r["arm"], r["tenant"])][(r["episode"], r["req_id"])] = float(r["engine_ms"])
    return out


def fig_pilot() -> None:
    """A fixed on 10 SMs: what each change costs against A alone with CPU arithmetic (per episode, and the median)."""
    d = defaultdict(list)
    for r in csv.DictReader((PILOT / "episodes.csv").open()):
        d[r["pair"]].append(float(r["change_pct"]))
    for k, v in d.items():
        num("pilot" + k, np.median(v), "{:+.1f}")
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 1.75))
    bars = [("BA", "CPU copies\nmemory", SALMON, SALMON_E), ("CA", "program B\nruns", LAV, LAV_E),
            ("DA", "both", ps.ORANGE, "black")]
    for x, (k, lab, fc, ec) in enumerate(bars):
        v = d[k]
        ax.bar(x, np.median(v), width=0.56, color=fc, ec=ec, lw=0.8)
        ax.scatter(np.full(len(v), x + 0.38), v, s=11, facecolor="white", edgecolor="black", lw=0.7, zorder=3)
        ax.text(x, max(np.median(v), 0) + 1.0, f"+{np.median(v):.1f}%", ha="center", va="bottom", fontsize=ps.F_TITLE,
                fontweight="bold")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(range(3), [b[1] for b in bars], fontsize=ps.F_TITLE)
    ax.set_xlim(-0.5, 2.65)
    ax.set_ylim(-9, 31)
    ax.set_ylabel("A's slowdown (%)")
    ax.grid(True, axis="y")
    fig.tight_layout(pad=0.3)
    ps.save(fig, OUT / "fig_pilot")
    plt.close(fig)


def fig_ledger() -> None:
    """Fig. 2: what slowed the measured model and what did not. A small picture shows each setup."""
    camp = campaign()
    s4 = by_id(S4)
    rows = []  # (group, icon, setup, model, slowdown %)

    def add(group, icon, setup, model, ratio, note=""):
        rows.append((group, icon, setup, model, (ratio - 1) * 100))
        print(f"ledger  {group:14s} {setup:52s} {model:8s} {(ratio - 1) * 100:+8.1f}%  {note}")

    G, V = "Gemma", "SmolVLA"
    r, k, n, *_ = matched(camp, "A1", "A0"); add(G, "ts2", "takes turns with GPU program B", G, r, f"{k}/{n}")
    num("eOneRatio", r, "{:.2f}"); num("eOneStarts", n, "{:d}")
    add(G, "ts3", "takes turns with GPU programs B and C", G, p(s4["s4-n3-timeslice-busy"], 50) / p(s4["s4-n1-alone"], 50))
    r, k, n, *_ = matched(camp, "P0", "A0"); add(G, "half", "gets half of the cores, nobody else runs", G, r, f"{k}/{n}")
    num("eThreePZeroRatio", r, "{:.2f}")
    r, k, n, *_ = matched(camp, "P1", "P0"); add(G, "mps2", "keeps its half, B runs on the other half", G, r, f"{k}/{n}")
    num("eThreeRatio", r, "{:.3f}"); num("eThreeSlower", k, "{:d}"); num("eThreeStarts", n, "{:d}")
    add(G, "mps3", "keeps its cores, B and C run on theirs", G, p(s4["s4-n3-6-4-2-busy"], 50) / p(s4["s4-n1-6sm"], 50))
    frame = next(l.split() for l in (MEM / "compare-e6.txt").read_text().splitlines() if l.startswith("frame_ms"))
    fa, fb = float(frame[1].replace(",", "")), float(frame[2].replace(",", ""))
    add(G, "copy", "runs while the CPU copies memory", G, fb / fa)
    num("eSixFrameA", fa, "{:,.1f}"); num("eSixFrameB", fb, "{:,.1f}")

    share = sharing()
    for tr, ct, icon, text in (("S2", "S0", "ts2", "takes turns with GPU program B"),
                               ("M0", "S0", "half", "gets half of the cores, nobody else runs"),
                               ("M2", "M0", "mps2", "keeps its half, B runs on the other half")):
        r, k, n, lo, hi = matched(share, tr, ct); add(V, icon, text, V, r, f"{k}/{n} [{(lo-1)*100:.1f}, {(hi-1)*100:.1f}]")
        num("share" + tr + "over" + ct, (r - 1) * 100, "{:.1f}")
    for tr, ct, nm in (("BM", "B0", "copyIdle"), ("BC", "B0", "mathIdle"), ("BM", "BC", "copyMath")):
        r, k, n, lo, hi = matched(camp, tr, ct)
        num(nm + "Pct", f"{(r-1)*100:.1f} [{(lo-1)*100:.1f}, {(hi-1)*100:.1f}] {k}/{n}")
        if ct == "B0":
            add(V, "copy" if tr == "BM" else "math", "runs while the CPU " + ("copies memory" if tr == "BM" else "does arithmetic"), V, r, f"{k}/{n}")
    for cond in ("B0", "BC", "BM"):
        v = [x for (c, t), xs in camp.items() if c == cond for x in xs.values()]
        num(f"eTwo{cond}Pfifty", np.median(v), "{:.1f}"); num(f"eTwo{cond}Pnn", np.percentile(v, 99), "{:.1f}")
    # Attention kernel's time inside its own turns, alone against two busy peers (text only). Alone the kernel never
    # shares the GPU, so its kernel time is its time on the GPU.
    fr = list(csv.DictReader((MEM / "flash-attn-by-frame.csv").open()))
    mean_col = lambda tag, col: np.mean([float(r[col]) for r in fr if f"-{tag}-" in r["capture"] and r["frame"] in ("2", "3", "4")])
    num("eFiveOnA", mean_col("n1", "kernel_ms"), "{:,.1f}"); num("eFiveOnB", mean_col("n3", "kernel_on_gpu_ms"), "{:,.1f}")

    reqs = []
    for path in (IDLE / "request-metrics.csv", IDLE / "confirmation" / "request-metrics.csv"):
        reqs += list(csv.DictReader(path.open()))
    g = defaultdict(list)
    for r in reqs:
        g[(r["regime"], r["cadence"])].append(float(r["engine_ms"]))
    hz = [r for r in reqs if r["regime"] == "default" and r["cadence"] == "one-hz"]
    gpu, eng = (np.array([float(r[c]) for r in hz]) for c in ("send_gpu_mhz", "engine_ms"))
    rank = lambda v: np.array([np.mean(np.flatnonzero(np.sort(v) == x)) for x in v])  # average ranks for ties
    num("hzGpuMhz", np.median(gpu), "{:.0f}"); num("hzMemMhz", np.median([float(r["send_memory_mhz"]) for r in hz]), "{:.0f}")
    num("hzSpearman", np.corrcoef(rank(gpu), rank(eng))[0, 1], "{:.2f}")
    num("btbDefaultOverPinned", (np.median(g[("default", "back-to-back")]) / np.median(g[("pinned", "back-to-back")]) - 1) * 100, "{:.1f}")
    add(V, "ramp", "idles between requests, clocks drop", V,
        np.median(g[("default", "one-hz")]) / np.median(g[("default", "back-to-back")]))
    add(V, "flat", "idles between requests, clocks pinned", V,
        np.median(g[("pinned", "one-hz")]) / np.median(g[("pinned", "back-to-back")]))

    # ---- drawing: picture | setup | model | bar
    ps.apply()
    H = 3.7
    fig = plt.figure(figsize=(ps.WIDTH_IN, H))
    ax = fig.add_axes([0.475, 0.115, 0.515, 0.8])
    ys, y, last, heads = [], 0.0, None, []
    for grp, *_ in rows:
        if grp != last:
            y += 0.75 if last else 0.0
            heads.append((y, grp)); last = grp
        ys.append(y); y += 1
    ax.set_ylim(y - 0.35, -0.65)
    for (grp, icon, setup, model, pct), yy in zip(rows, ys):
        slowed = pct >= 5
        ax.barh(yy, max(pct, 0.05), height=0.66, color=ps.ORANGE if slowed else ps.BLUE, ec="black", lw=0.6)
        ax.text(max(pct, 0.05) * 1.07 + 0.08, yy, f"+{pct:.0f}%" if pct >= 30 else f"+{pct:.1f}%", va="center",
                fontsize=ps.F_TEXT, fontweight="bold" if slowed else None)
    ax.set_xscale("symlog", linthresh=10, linscale=0.8)
    ax.set_xlim(0, 480)
    ax.set_xticks([0, 5, 10, 30, 100, 300], ["0", "5", "10", "30", "100", "300"])
    ax.set_yticks([])
    ax.grid(True, axis="x")
    ax.set_xlabel("slowdown of GPU program A, median (%)")
    ax.legend([ps.swatch(ps.ORANGE), ps.swatch(ps.BLUE)], ["slowed A (5% or more)", "did not (under 5%)"],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=ps.F_TEXT)

    # Left side, in inches, y aligned with the bars.
    L = fig.add_axes([0, 0, 0.475, 1]); L.set_xlim(0, 0.475 * ps.WIDTH_IN); L.set_ylim(0, H); L.axis("off")
    top, bot = (0.115 + 0.8) * H, 0.115 * H
    lo, hi = -0.65, y - 0.35
    to = lambda v: top - (v - lo) / (hi - lo) * (top - bot)
    unit = (top - bot) / (hi - lo)
    for (y0, grp) in heads:
        L.text(0.05, to(y0), grp, fontsize=ps.F_TITLE, fontweight="bold", va="center")
        L.text(0.05, to(y0 + 0.62), {"Gemma": "one frame", "SmolVLA": "one refill"}[grp], fontsize=ps.F_SMALL,
               va="center", style="italic", color=ps.MUTED)
        if y0:
            L.plot([0.03, 0.475 * ps.WIDTH_IN - 0.05], [to(y0 - 0.87)] * 2, color="#c8c8c8", lw=0.6)

    def cell(x, yc, w, h, who):
        fc, ec = {"A": (MINT, MINT_E), "B": (LAV, LAV_E), "C": (SKY, "#1F6E9C"), "cpu": (SALMON, SALMON_E),
                  "none": ("white", "#8a8a8a")}[who]
        L.add_patch(plt.Rectangle((x, yc), w, h, fc=fc, ec=ec, lw=0.6))
        if who in "ABC" and h > 0.05 and w > 0.06:
            L.text(x + w / 2, yc + h / 2 - 0.003, who, ha="center", va="center", fontsize=5.4)

    def draw_icon(icon, yc):
        x0, w, h = 0.66, 0.5, unit * 0.74
        b = yc - h / 2
        if icon in ("ts2", "ts3"):  # turns, left to right
            seq = "ABABAB" if icon == "ts2" else "ABCABC"
            for i, who in enumerate(seq):
                cell(x0 + i * w / 6, b, w / 6, h, who)
        elif icon in ("half", "mps2", "mps3"):  # cores, split side by side
            parts = {"half": [("A", 0.5), ("none", 0.5)], "mps2": [("A", 0.5), ("B", 0.5)],
                     "mps3": [("A", 0.5), ("B", 1 / 3), ("C", 1 / 6)]}[icon]
            x = x0
            for who, f in parts:
                cell(x, b, w * f, h, who); x += w * f
            for f in [0.5] + ([5 / 6] if icon == "mps3" else []):
                L.plot([x0 + w * f] * 2, [b - 0.01, b + h + 0.01], color="black", lw=1.6)
        elif icon in ("copy", "math"):
            cell(x0, b, w * 0.34, h, "A")
            L.add_patch(plt.Rectangle((x0 + w * 0.62, b), w * 0.38, h, fc=SALMON, ec=SALMON_E, lw=0.6))
            L.text(x0 + w * 0.81, yc - 0.003, "CPU", ha="center", va="center", fontsize=4.8)
            if icon == "copy":
                L.annotate("", xy=(x0 + w * 0.345, yc), xytext=(x0 + w * 0.61, yc),
                           arrowprops=dict(arrowstyle="<|-|>", lw=1.3, color="#c62828", shrinkA=0, shrinkB=0, mutation_scale=5))
        else:  # clock trace
            L.add_patch(plt.Rectangle((x0, b), w, h, fc="white", ec="black", lw=0.6))
            hi_, lo_ = b + h * 0.78, b + h * 0.24
            if icon == "flat":
                L.plot([x0 + 0.03, x0 + w - 0.03], [hi_, hi_], color=ps.BLUE, lw=1.3)
            else:
                xs = [0.03, 0.12, 0.14, 0.23, 0.29, 0.36, 0.38, 0.47]
                L.plot([x0 + v for v in xs], [hi_, hi_, lo_, lo_, hi_, hi_, lo_, lo_], color=ps.ORANGE, lw=1.3)

    for (grp, icon, setup, model, pct), yy in zip(rows, ys):
        draw_icon(icon, to(yy))
        L.text(1.24, to(yy), setup, fontsize=ps.F_TEXT, va="center")
    hy = top + 0.08
    L.text(0.91, hy, "setup", fontsize=ps.F_TEXT, ha="center", va="bottom", style="italic")
    L.text(1.24, hy, "GPU program A ...", fontsize=ps.F_TEXT, va="bottom", style="italic")
    L.text(0.05, hy, "A is", fontsize=ps.F_TEXT, va="bottom", style="italic")
    ps.save(fig, OUT / "fig_ledger")
    plt.close(fig)


# ---------------------------------------------------------------- the CPU memory result: E2 and E6
def e4_family(k: str) -> str:
    """SmolVLA kernel families: nvjet* are cuBLAS's large matrix multiplies on Thor."""
    if k.startswith("nvjet"):
        return "large matmul"
    return "small matmul" if "gemm" in k else "element-wise" if "elementwise" in k else "other"


def e4_kernels() -> dict[tuple[str, str], list[float]]:
    """(condition, family) -> kernel ms per refill, one value per traced round. Written by figures/e4_split.py."""
    acc = defaultdict(float)
    for r in csv.DictReader((GEN / "e4_kernels.csv").open()):
        acc[(r["condition"], e4_family(r["kernel"]), r["block"])] += float(r["ms_per_refill"])
    out = defaultdict(list)
    for (c, f, b), v in sorted(acc.items()):
        out[(c, f)].append(v)
    return out


def fig_cpumem() -> None:
    camp = campaign()
    ps.apply()
    fig, (a1, a3, a2) = plt.subplots(1, 3, figsize=(ps.WIDTH_IN, 1.95), gridspec_kw={"width_ratios": [1, 1.25, 1.05]})
    e4 = e4_kernels()
    fams = ["large matmul", "small matmul", "element-wise", "other"]
    for i, f in enumerate(fams):
        for j, (c, col) in enumerate((("BC", BLUE2), ("BM", ps.ORANGE))):
            v = e4[(c, f)]
            a3.bar(i + (j - 0.5) * 0.36, np.mean(v), width=0.36, color=col, ec="black", lw=0.6)
        d = [(m / a - 1) * 100 for m, a in zip(e4[("BM", f)], e4[("BC", f)])]
        a3.text(i, max(np.mean(e4[("BM", f)]), np.mean(e4[("BC", f)])) + 0.8, f"{np.mean(d):+.0f}%", ha="center",
                va="bottom", fontsize=ps.F_SMALL)
        num("eFour" + f.title().replace(" ", "").replace("-", "") + "Pct", ", ".join(f"{x:+.1f}" for x in d))
    a3.set_xticks(range(4), ["large\nmatmul", "small\nmatmul", "element-\nwise", "other"])
    a3.set_ylim(0, 37)
    a3.set_ylabel("GPU kernel time (ms per chunk)", labelpad=1)
    a3.grid(True, axis="y")
    a3.legend([ps.swatch(BLUE2), ps.swatch(ps.ORANGE)], ["arithmetic", "copies"], loc="lower center",
              bbox_to_anchor=(0.5, 0.98), ncol=2, fontsize=ps.F_SMALL, handlelength=0.9, columnspacing=0.8,
              handletextpad=0.3)
    ps.panel_title(a3, "b", "SmolVLA's kernels")
    conds = [("B0", "idle", ps.BLUE), ("BC", "arithmetic", BLUE2), ("BM", "copies", ps.ORANGE)]
    for i, (c, lab, col) in enumerate(conds):
        v = [x for (cc, t), xs in camp.items() if cc == c for x in xs.values()]
        for j, (q, alpha) in enumerate(((50, 1.0), (99, 0.45))):
            val = np.percentile(v, q)
            a1.bar(j + (i - 1) * 0.27, val, width=0.27, color=col, ec="black", lw=0.6, label=lab if j == 0 else None)
            a1.text(j + (i - 1) * 0.27, val + 4, f"{val:.0f}", ha="center", va="bottom", fontsize=ps.F_SMALL)
    a1.set_xticks([0, 1], ["p50", "p99"])
    a1.set_ylim(0, 270)
    a1.set_ylabel("SmolVLA time (ms)", labelpad=1)
    a1.grid(True, axis="y")
    a1.legend(loc="lower center", bbox_to_anchor=(0.42, 0.98), ncol=3, fontsize=ps.F_SMALL - 0.5, handlelength=0.9,
              columnspacing=0.6, handletextpad=0.3)
    ps.panel_title(a1, "a", "SmolVLA under load on 4 CPU cores")

    # (c) Gemma by kernel family: slowdown under CPU copies, with each family's share of the kernel time alone
    fam = {}
    for l in (MEM / "compare-e6.txt").read_text().split("family (ms/frame)")[1].split("kernel group")[0].splitlines():
        f = l.rsplit(None, 3)
        if len(f) == 4 and f[1].replace(".", "").isdigit():
            fam[f[0].strip()] = (float(f[1]), float(f[2]))
    tot = sum(a for a, _ in fam.values())
    show = [("attention", "attention"), ("matmul", "matmul"), ("elementwise", "element-\nwise"), ("copy / convert", "copy")]
    for x, (key, lab) in enumerate(show):
        a, b = fam[key]
        pct = (b / a - 1) * 100
        a2.bar(x, pct, width=0.62, color=ps.ORANGE, ec="black", lw=0.6)
        a2.text(x, pct + 1, f"+{pct:.0f}%" if pct >= 1 else f"+{pct:.1f}%", ha="center", va="bottom", fontsize=ps.F_SMALL)
        num("eSixFam" + "".join(c for c in key.title() if c.isalpha()), f"{pct:.1f} share {100 * a / tot:.0f}")
    a2.set_xticks(range(len(show)), [f"{lab}\n({100 * fam[key][0] / tot:.0f}%)" for key, lab in show])
    a2.set_ylim(0, 45)
    a2.set_ylabel("slowdown with copies (%)", labelpad=1)
    a2.grid(True, axis="y")
    ps.panel_title(a2, "c", "Gemma's kernels (share of frame)")
    fig.tight_layout(w_pad=0.6)
    fig.subplots_adjust(bottom=0.3)
    ps.save(fig, OUT / "fig_cpumem")
    plt.close(fig)


# ---------------------------------------------------------------- the harness and where we perturb the machine
def fig_method() -> None:
    from matplotlib.patches import FancyBboxPatch

    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 2.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 69); ax.axis("off")

    def area(x, y, w, h, fc, ec, label):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fc, ec=ec, lw=0.8))
        ax.text(x + 1.5, y + h - 1.2, label, fontsize=ps.F_TITLE, fontweight="bold", va="top")

    def node(x, y, w, h, text, fc="white", ec="black"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=ps.F_SMALL, linespacing=1.1)

    def arrow(x0, y0, x1, y1, style="-|>", color="black"):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle=style, lw=0.8, color=color, shrinkA=0, shrinkB=0, mutation_scale=6))

    def tag(x, y, n):
        ax.add_patch(plt.Circle((x, y), 2.1, fc="black", ec="black", zorder=6))
        ax.text(x, y - 0.1, str(n), color="white", ha="center", va="center", fontsize=ps.F_SMALL - 0.5,
                fontweight="bold", zorder=7)

    area(0, 20, 62, 49, "#EFEDFB", LAV_E, "CPU")
    area(66, 20, 34, 49, "#EFEDFB", LAV_E, "GPU")
    node(2, 48, 14, 11, "feeder,\nevery $T$")
    node(21, 48, 16, 11, "mailbox,\ndepth 1")
    node(42, 48, 17, 11, "engine", MINT, MINT_E)
    arrow(16, 53.5, 21, 53.5); arrow(37, 53.5, 42, 53.5); arrow(59, 53.5, 69, 53.5)
    node(2, 23, 35, 10.5, "CPU program,\ncopies or arithmetic", SALMON, SALMON_E)
    node(2, 36, 35, 9, "raw records, sampler (10 ms)")
    arrow(50.5, 48, 37, 40.5)
    node(69, 47, 28, 12, "GPU program A\n(measured)", MINT, MINT_E)
    node(69, 34.5, 28, 11, "GPU program B", LAV, LAV_E)
    node(69, 23, 28, 8, "L2, 32 MiB")
    node(0, 0, 100, 10, "shared LPDDR5X DRAM, 273 GB/s peak", "#F4F4F4")
    arrow(83, 23, 83, 10, "<|-|>"); arrow(19.5, 23, 19.5, 10, "<|-|>", SALMON_E)
    tag(97, 46.2, 1); tag(97, 31.5, 2); tag(24, 15.5, 3); tag(90, 64.5, 4)
    ax.text(87.4, 64.5, "clock", fontsize=ps.F_SMALL, ha="right", va="center")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.01)
    ps.save(fig, OUT / "fig_method")
    plt.close(fig)


def write_numbers() -> None:
    GEN.mkdir(exist_ok=True)
    lines = ["% Generated by figures/make_figures.py from raw requests.csv tables and Frameglass bundles. Do not edit."]
    for k, v in NUM.items():
        macro = "".join(ch for ch in k if ch.isalpha())
        digits = "".join(ch for ch in k if ch.isdigit())
        words = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
        macro += "".join(words[int(d)] for d in digits)
        lines.append(f"\\newcommand{{\\N{macro}}}{{{v.replace(',', '{,}')}}}")
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    fig_method()
    fig_ledger()
    fig_cpumem()
    fig_pilot()
    fig_capacity()
    fig_frameglass()
    fig_breakdown()
    fig_period()
    fig_ablations()
    s1_numbers()
    budget()
    write_numbers()
    print(f"wrote figures to {OUT} and {GEN / 'numbers.tex'}")
