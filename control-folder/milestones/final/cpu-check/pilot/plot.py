"""Render the pilot's five matched comparisons in the reviewed paper's colour scheme."""

import csv
import math
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FuncFormatter
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
with (ROOT / "episodes.csv").open() as f:
    rows = list(csv.DictReader(f))
pairs = [
    ("BA", "CPU copies, no peer", "B / A"),
    ("DC", "CPU copies, with peer", "D / C"),
    ("CA", "Peer, with arithmetic", "C / A"),
    ("DB", "Peer, with copies", "D / B"),
    ("BC", "Copies alone vs. peer + arithmetic", "B / C"),
]
if any(sum(r["pair"] == pair for r in rows) != 4 for pair, _, _ in pairs):
    raise RuntimeError("Need matched inputs for all comparisons")
values = [float(r["change_pct"]) for r in rows] + [0]
lo = 5 * math.floor((min(values) - 2) / 5)
hi = 5 * math.ceil((max(values) + 2) / 5)
ink = "#183348"
teal = "#00786E"
plt.rcParams.update(
    {
        "font.size": 10.5,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "pdf.fonttype": 42,
    }
)
fig, ax = plt.subplots(figsize=(10.8, 4.15))
fig.subplots_adjust(left=0.368, right=0.875, top=0.83, bottom=0.19)
ax.set_xlim(lo, hi)
ax.set_ylim(-0.5, 4.5)
ax.set_yticks([])
ax.xaxis.set_major_locator(MultipleLocator(5 if hi - lo <= 45 else 10))
ax.xaxis.set_major_formatter(FuncFormatter(lambda x, p: f"{x:g}%"))
ax.tick_params(axis="x", length=0, pad=6)
ax.grid(axis="x", color="#DFE7EB", lw=0.8)
ax.axvline(0, color=ink, lw=1.1)
for spine in ax.spines.values():
    spine.set_visible(False)
axis = ax.get_yaxis_transform()
for y in (0.5, 2.5):
    ax.plot([-0.7, 1.20], [y, y], transform=axis, lw=0.8, color="#CDD5D9", clip_on=False)
for i, (pair, title, letters) in enumerate(pairs):
    y = 4 - i
    rs = sorted([r for r in rows if r["pair"] == pair], key=lambda r: int(r["episode"]))
    assert len(rs) == 4
    factors = [float(r["change_pct"]) for r in rs]
    mid = st.median(factors)
    ax.scatter(
        factors,
        [y - 0.20, y - 0.065, y + 0.065, y + 0.20],
        s=34,
        c="#7797AF",
        edgecolors="white",
        lw=0.6,
        zorder=3,
    )
    ax.scatter(mid, y, color=teal, marker="D", s=56, edgecolors="white", lw=0.7, zorder=4)
    ax.text(-0.705, y, title, transform=axis, va="center", fontsize=10.4)
    ax.text(
        -0.026, y, letters, ha="right", va="center", transform=axis, fontsize=10, color="#49697A"
    )
    ax.text(
        1.187,
        y,
        f"{mid:+.1f}%",
        ha="right",
        va="center",
        transform=axis,
        color=teal,
        fontweight="bold",
    )
ax.set_xlabel("Change in target refill time relative to each row’s control", labelpad=9)
fig.text(
    0.010, 0.925, "SmolVLA on a fixed 10-SM partition", fontsize=13, weight="bold", va="center"
)
fig.legend(
    handles=[
        Line2D([], [], color="#7797AF", marker="o", ls="", label="Episode"),
        Line2D([], [], color=teal, marker="D", ls="", label="Median across 4 episodes"),
    ],
    loc="center right",
    bbox_to_anchor=(0.98, 0.925),
    frameon=False,
    ncol=2,
    handletextpad=0.1,
)
for ext in ("pdf", "png"):
    fig.savefig(
        ROOT / f"pilot.{ext}", dpi=165, facecolor="white", bbox_inches="tight", pad_inches=0.12
    )
