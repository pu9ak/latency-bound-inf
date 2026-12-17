"""Render the poster figures and a comparison sheet from tenant 0's December 5 runs."""
import csv
import subprocess
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[2] / "results"
for filename in ["LinLibertine_R.otf", "LinLibertine_RB.otf"]:
    font_manager.fontManager.addfont(subprocess.check_output(["kpsewhich", filename], text=True).strip())
plt.rcParams.update({"font.family": "Linux Libertine O", "font.size": 14, "pdf.fonttype": 3,
                     "axes.spines.top": False, "axes.spines.right": False})
colors = ["#0D8A99", "#C83E4D", "#475569"]
styles = ["-", "--", ":"]
names = ["6/4/2 SMs", "4/4/4 SMs", "Time-slicing"]


def records(folder):
    with (RESULTS / folder / "requests.csv").open() as source:
        return [r for r in csv.DictReader(source) if r["tenant"] == "0"]


shared = records("2026-12-05-s4-partition-size")
latencies = []
for suffix in ["6-4-2-busy", "4-4-4-busy", "timeslice-busy"]:
    rows = [r for r in shared if r["cell"].startswith("s4-n3-" + suffix + "-")]
    assert len(rows) == 60 and all(r["outcome"] == "ok" for r in rows)
    latencies.append(sorted(float(r["t_last_token"]) - float(r["t_arrival"]) for r in rows))

solo = records("2026-12-05-s2-period")
periods = [20, 5, 2, 1.5]
outcomes = []
for period in periods:
    rows = sorted((r for r in solo if r["cell"].startswith(f"s2-alone-T{period}-")),
                  key=lambda r: int(r["req_id"]))
    assert len(rows) == 60 and all(r["outcome"] in {"ok", "overwritten"} for r in rows)
    outcomes.append([2 if r["outcome"] == "overwritten" else
                     int(float(r["t_last_token"]) > float(r["t_scheduled"]) + period) for r in rows])

build_ab = records("2026-12-10-build-ab-20sm")
ab_bars = []
for prefix, label in [("ab-old-T5-20261210-031535", "Old (CUDA cores)"),
                      ("ab-new-T5-20261210-032134", "New (head-72 MMA)")]:
    rows = [r for r in build_ab if r["cell"] == prefix]
    assert len(rows) == 60 and all(r["outcome"] == "ok" for r in rows)
    frame_s = [float(r["t_last_token"]) - float(r["t_arrival"]) for r in rows]
    eng_s = [(float(r["engine_prompt_ms"]) + float(r["engine_decode_ms"])) / 1000.0 for r in rows]
    host_s = [f - e for f, e in zip(frame_s, eng_s)]
    ab_bars.append((label, median(eng_s), median(host_s), median(frame_s)))


def cdf(ax):
    for values, name, color, style in zip(latencies, names, colors, styles):
        ax.step([4, *values, 8], [0, *range(1, 61), 60], where="post", linewidth=2.5,
                color=color, ls=style, label=name)
    ax.axvline(5, color="#333333", lw=1, ls="--")
    ax.text(5.03, 29, "5 s deadline", va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set(xlim=(4, 8), ylim=(-3, 63), xticks=[4, 5, 6, 7, 8], yticks=[0, 30, 60],
           xlabel="Seconds since image arrival", ylabel="Images answered (of 60)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.05), ncol=3, frameon=False, columnspacing=1)


def strip(ax):
    for i, (values, color) in enumerate(zip(latencies, colors)):
        ax.plot(values, [i] * len(values), "|", color=color, markersize=14, alpha=.6)
        ax.plot(median(values), i, "D", color="black", markersize=6)
    ax.axvline(5, ls="--", color="black", linewidth=1)
    ax.set(yticks=range(3), yticklabels=names, xlabel="Seconds to answer (diamond = median)",
           xlim=(4, 8), ylim=(2.5, -.5))


def arrival(ax, chronological=False):
    labels = ["On time", "Answered late", "Replaced"]
    for y, row in enumerate(outcomes):
        left = 0
        for k, color in enumerate(colors):
            count = row.count(k)
            if chronological:
                indices = [i for i, value in enumerate(row) if value == k]
                ax.bar(indices, [.55] * count, width=.84, bottom=y-.275, color=color)
            elif count:
                ax.barh(y, count, left=left, height=.66, color=color)
                ax.text(left + count/2, y, str(count), ha="center", va="center", color="white",
                        fontweight="bold")
                left += count
    ax.set(yticks=range(4), yticklabels=[f"Every {p} s" for p in periods], ylim=(3.55,-.55))
    if chronological:
        ax.set(xticks=[0,19,39,59], xticklabels=[1,20,40,60], xlabel="Image number in arrival order")
    else:
        ax.set(xticks=[], xlim=(0,60))
    ax.spines["bottom"].set_visible(chronological)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,labels)], frameon=False,
              loc="lower center", bbox_to_anchor=(.48,1.04), ncol=3, columnspacing=1)


def kernel_ab(ax):
    eng_color, host_color = "#0D8A99", "#475569"
    for y, (label, eng, host, total) in enumerate(ab_bars):
        ax.barh(y, eng, height=.58, color=eng_color)
        ax.barh(y, host, left=eng, height=.58, color=host_color)
        ax.text(eng / 2, y, f"{eng:.2f} s", ha="center", va="center", color="white", fontweight="bold")
        note = f"{total:.2f} s  (−49%, 1.95×)" if y == 1 else f"{total:.2f} s"
        ax.text(eng + host + 0.04, y, note, ha="left", va="center",
                color="#0D8A99" if y == 1 else "#1B365D", fontweight="bold")
    ax.set(yticks=range(len(ab_bars)), yticklabels=[b[0] for b in ab_bars],
           ylim=(1.52, -.52), xlim=(0, 1.88), xticks=[0, 0.5, 1.0, 1.5],
           xlabel="Solo median frame latency on 20 SMs (s)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(handles=[Patch(color=eng_color, label="GPU engine (prefill + vision)"),
                       Patch(color=host_color, label="Host & transport (~0.14 s)")],
              frameon=False, loc="lower center", bbox_to_anchor=(.45, 1.05), ncol=2, columnspacing=1.2)


for name, plot, height, left, bottom, top in [
    ("sharing-cdf", cdf, 2.05, .13, .29, .78),
    ("arrival-outcomes", arrival, 1.80, .13, .05, .78),
    ("kernel-ab", kernel_ab, 1.85, .25, .29, .78),
]:
    fig, ax = plt.subplots(figsize=(8, height))
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    fig.subplots_adjust(left=left, right=.98, bottom=bottom, top=top)
    plot(ax)
    fig.savefig(HERE / (name + ".pdf"), transparent=True)
    plt.close(fig)

with PdfPages(HERE / "plot-options.pdf") as pdf:
    for title, choices in [
        ("GPU sharing on the 12-SM boot", [(cdf, "A   How many images have an answer by time t?"),
                                         (strip, "B   Where do the individual response times fall?")]),
        ("Solo inference at four arrival periods", [(arrival, "A   How many images had each outcome?"),
         (lambda ax: arrival(ax, True), "B   When in the run did images get replaced?")])]:
        fig, axes = plt.subplots(2, 1, figsize=(9, 10))
        fig.subplots_adjust(left=.20, right=.96, top=.80, bottom=.09, hspace=1.12)
        fig.suptitle(title, fontsize=23, y=.97)
        for ax, (draw, heading) in zip(axes, choices):
            draw(ax)
            ax.text(0, 1.40, heading, transform=ax.transAxes, fontsize=16, fontweight="bold")
        pdf.savefig(fig)
        plt.close(fig)
print("Sharing medians:", [round(median(v),2) for v in latencies])
print("Answered by 5 / 7 seconds:", [[sum(t <= d for t in v) for d in (5,7)] for v in latencies])
print("On time / late / replaced:", [[r.count(k) for k in range(3)] for r in outcomes])
