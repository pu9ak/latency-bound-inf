"""Three candidate designs for Fig. 1 (schematics, no data). Writes figures/options/fig1_{1,2,3}.{pdf,png}."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (paper look: colours, fonts, ps overrides)
from matplotlib.patches import FancyBboxPatch  # noqa: E402

ps, plt = mf.ps, mf.plt
MINT, LAV, SAL = mf.MINT, mf.LAV, mf.SALMON
ME, LE, SE, VERM = mf.MINT_E, mf.LAV_E, mf.SALMON_E, mf.VERM
RED, GREEN = "#c62828", "#2e7d32"
OPT = mf.OUT / "options"


def save(fig, n):
    OPT.mkdir(exist_ok=True)
    ps.save(fig, OPT / f"fig1_{n}")


def option1():
    """Bars: how long one frame of A takes under each mechanism, and why."""
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 2.05))
    rows = [("A alone", 3.0, 0, 0), ("Time-slicing", 3.0, 3.0, 0.7), ("MPS partition", 4.3, 0, 0.8),
            ("MIG instance", 4.3, 0, 0.8), ("Partition + OS\nmemory isolation", 4.3, 0, 0)]
    for y, (name, work, wait, cpu) in enumerate(rows):
        ax.barh(y, work, color=MINT, ec=ME, lw=0.8, height=0.62)
        if wait:
            ax.barh(y, wait, left=work, color=LAV, ec=LE, lw=0.8, height=0.62)
        if cpu:
            ax.barh(y, cpu, left=work + wait, color=SAL, ec=SE, lw=0.8, height=0.62)
    ax.axvline(5.4, color=VERM, ls=ps.DEADLINE_LS, lw=1.3)
    ax.text(5.4, -0.62, "deadline", color=VERM, fontsize=ps.F_SMALL, ha="center", va="bottom")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis(); ax.set_ylim(4.5, -0.6)
    ax.set_xlim(0, 7.4); ax.set_xticks([])
    ax.set_xlabel("time to answer one frame of GPU program A")
    ax.legend([ps.swatch(MINT, ec=ME), ps.swatch(LAV, ec=LE), ps.swatch(SAL, ec=SE)],
              ["A runs", "waits for GPU program B", "slowed by CPU program"], loc="lower center",
              bbox_to_anchor=(0.36, 1.07), ncol=3, fontsize=ps.F_SMALL, handlelength=1.0, columnspacing=0.8,
              handletextpad=0.4)
    fig.tight_layout()
    save(fig, 1)


def rbox(ax, x, y, w, h, text="", fc="white", ec="black", lw=0.8, fs=None, weight=None, r=1.2, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs or ps.F_SMALL, fontweight=weight,
                linespacing=1.1, zorder=z + 1)


def arrow(ax, x0, y0, x1, y1, color="black", lw=1.2, style="<|-|>", z=3):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=z,
                arrowprops=dict(arrowstyle=style, lw=lw, color=color, shrinkA=0, shrinkB=0, mutation_scale=7))


def option2():
    """One map of the chip: which paths are guarded today and which one is not."""
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.COLUMN_IN, 1.95))
    ax.set_xlim(0, 100); ax.set_ylim(0, 57); ax.axis("off")
    rbox(ax, 0, 27, 59, 30, fc="#F7F7F7"); ax.text(2, 54.6, "GPU", fontsize=ps.F_TITLE, fontweight="bold", va="top")
    rbox(ax, 66, 27, 34, 30, fc="#F7F7F7"); ax.text(68, 54.6, "CPU", fontsize=ps.F_TITLE, fontweight="bold", va="top")
    rbox(ax, 3, 31, 23, 16, "GPU\nprogram A", MINT, ME, fs=ps.F_TEXT)
    rbox(ax, 33, 31, 23, 16, "GPU\nprogram B", LAV, LE, fs=ps.F_TEXT)
    rbox(ax, 70, 31, 26, 16, "CPU\nprogram", SAL, SE, fs=ps.F_TEXT)
    ax.plot([29.5, 29.5], [29.5, 48.5], color=GREEN, lw=3, solid_capstyle="round", zorder=4)
    ax.text(29.5, 49.3, "MPS, MIG", ha="center", va="bottom", fontsize=ps.F_SMALL, color=GREEN, fontweight="bold")
    rbox(ax, 0, 0, 100, 11, "one shared memory (DRAM)", "#ECECEC", fs=ps.F_TEXT)
    arrow(ax, 14.5, 31, 14.5, 11, ME); arrow(ax, 44.5, 31, 44.5, 11, LE)
    arrow(ax, 83, 31, 83, 11, RED, lw=3.2)
    ax.plot([29.5, 29.5], [12.5, 25.5], color=GREEN, lw=3, solid_capstyle="round", zorder=4)
    ax.text(31.2, 19, "MIG", ha="left", va="center", fontsize=ps.F_SMALL, color=GREEN, fontweight="bold")
    ax.text(80.5, 19, "nothing limits\nthis traffic", ha="right", va="center", fontsize=ps.F_SMALL, color=RED,
            fontweight="bold", linespacing=1.1)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.99, bottom=0.01)
    save(fig, 2)


def option3():
    """Four small chips: walls show what each mechanism separates."""
    ps.apply()
    fig, axes = plt.subplots(2, 2, figsize=(ps.COLUMN_IN, 3.0))
    names = ["Time-slicing", "MPS partition", "MIG instance", "Partition + OS isolation"]
    checks = [(False, False), (True, False), (True, False), (True, True)]
    for i, (ax, name, (gpu_ok, cpu_ok)) in enumerate(zip(axes.flat, names, checks)):
        ax.set_xlim(0, 100); ax.set_ylim(-31, 72); ax.axis("off")
        ax.set_title(name, fontsize=ps.F_TITLE, pad=1, loc="center")
        # GPU cores
        if i == 0:
            for k, p in enumerate("ABAB"):
                rbox(ax, k * 16, 36, 16, 32, p, MINT if p == "A" else LAV, ME if p == "A" else LE, r=0.2, fs=ps.F_TITLE)
        else:
            rbox(ax, 0, 36, 32, 32, "A", MINT, ME, r=0.2, fs=ps.F_TITLE)
            rbox(ax, 32, 36, 32, 32, "B", LAV, LE, r=0.2, fs=ps.F_TITLE)
            ax.plot([32, 32], [35, 69], color="black", lw=2.6, zorder=5)
        rbox(ax, 72, 36, 28, 32, "CPU\nprogram", SAL, SE, r=0.2)
        # memory
        rbox(ax, 0, 0, 100, 22, "", "#ECECEC", r=0.2)
        ax.text(66, 15.5, "memory", ha="center", va="center", fontsize=ps.F_SMALL, zorder=6)
        if i == 2:
            ax.plot([32, 32], [-1, 23], color="black", lw=2.6, zorder=3)
        arrow(ax, 16, 36, 16, 22, ME); arrow(ax, 48, 36, 48, 22, LE)
        if cpu_ok:
            ax.plot([86, 86], [36, 29.5], color=RED, lw=2.4, zorder=4)
            ax.plot([74, 98], [28, 28], color="black", lw=2.6, zorder=5)
        else:
            ax.plot([86, 86], [36, 6.5], color=RED, lw=2.4, zorder=6, solid_joinstyle="miter")
            arrow(ax, 87.2, 6.5, 12, 6.5, RED, lw=2.4, style="-|>", z=6)
        for r, (txt, ok) in enumerate((("A keeps its cores", gpu_ok), ("A is safe from the CPU", cpu_ok))):
            ax.text(8, -9 - 14 * r, "\u2713" if ok else "\u2717", color=GREEN if ok else RED, family="DejaVu Sans",
                    fontweight="bold", fontsize=ps.F_TITLE, ha="center", va="center")
            ax.text(15, -9 - 14 * r, txt, fontsize=ps.F_TEXT, ha="left", va="center")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.0, hspace=0.16, wspace=0.1)
    save(fig, 3)


CHOICE = 3  # which option the paper uses

if __name__ == "__main__":
    option1(); option2(); option3()
    for ext in ("pdf", "png"):
        (mf.OUT / f"fig_takeaway.{ext}").write_bytes((OPT / f"fig1_{CHOICE}.{ext}").read_bytes())
