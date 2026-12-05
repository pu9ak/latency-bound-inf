"""Write the P4 report's tables and number macros from repo outputs, so no number is typed by hand.

Inputs (all in the repository):
- results/2026-12-05-s4-partition-size/command-output/partition.txt (harness.partition)
- p4/command-output/cp_bounds.txt (Clopper-Pearson, harness/bounds.py @ ce224a1)
- p4/command-output/s2-prediction.md (frozen S2 prediction, sha256 checked)
- optional: --s2-compare FILE, harness.compare output for the S2 cells (measured columns)

Outputs: control-folder/milestones/p4/generated/*.tex

    uv run python control-folder/milestones/p4/make_tables.py \
        [--s2-compare results/<s2>/command-output/compare.txt]
"""

import argparse
import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
S4 = REPO / "results/2026-12-05-s4-partition-size/command-output/partition.txt"
CP = HERE / "command-output/cp_bounds.txt"
S2_PREDICTION = HERE / "command-output/s2-prediction.md"
S2_PREDICTION_SHA256 = "481e7942e042f390475a6d100de114c6c8c3668e7cf575a75b0b1cc9238df3d4"
OUT = HERE / "generated"

S2_COMMANDS = (
    "rsync -a jetson-thor:/data/projects/rohan/runs/s2-gate3-12sm/rep1/ <scratch>/s2/; "
    "uv run python -m harness.collect <scratch>/s2/s2-* -o results/<date>-s2-gate3; "
    "uv run python -m harness.compare results/<date>-s2-gate3 "
    "> results/<date>-s2-gate3/command-output/compare.txt"
)


def markdown_tables(text: str) -> list[list[dict[str, str]]]:
    """Every markdown table in text, as a list of rows keyed by header."""
    tables, block = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        if block:
            # A repeated header (the fit table has "residual ms" for frame, then engine) gets " 2".
            header = [h if h not in block[0][:i] else f"{h} 2" for i, h in enumerate(block[0])]
            rows = block[2:]
            tables.append([dict(zip(header, row, strict=True)) for row in rows])
            block = []
    return tables


def macro_name(*parts: str) -> str:
    """A LaTeX macro name (letters only) from parts: ("p50", "n1-6sm") -> PFiveZeroNOneSixSm."""
    words = "zero one two three four five six seven eight nine".split()
    name = "".join(p.title() for p in parts)
    name = re.sub(r"\d", lambda m: words[int(m.group())].title(), name)
    return re.sub(r"[^A-Za-z]", "", name)


def ms_to_s(value: str) -> str:
    return f"{float(value) / 1000:.2f}"


def thousands(value: str) -> str:
    """24862 -> 24{,}862 for LaTeX."""
    return f"{int(value):,}".replace(",", "{,}")


def s4_outputs(text: str) -> tuple[list[str], str, str]:
    cells, fit_table, admit_table, deadline_table = markdown_tables(text)
    macros = []

    def define(name: str, value: str) -> None:
        macros.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    for row in cells:
        cell = row["cell"].removeprefix("s4-")
        define(macro_name("p50", cell), ms_to_s(row["frame p50 ms"]))
        define(macro_name("p99", cell), ms_to_s(row["frame p99 ms"]))
        define(macro_name("engine", cell), ms_to_s(row["engine p50 ms"]))
        define(macro_name("p50ms", cell), row["frame p50 ms"])
        define(macro_name("ramp", cell), row["clock ramp p50 (max) ms"].split()[0])
        define(macro_name("outside", cell), row["outside engine p50 ms"])

    frame_fit = re.search(r"frame time: a = ([\d.]+) ± ([\d.]+) ms, b = (\d+) ± (\d+)", text)
    engine_fit = re.search(r"engine time: a = ([\d.]+) ± ([\d.]+) ms, b = (\d+) ± (\d+)", text)
    define("fitA", frame_fit[1])
    define("fitAse", frame_fit[2])
    define("fitB", thousands(frame_fit[3]))
    define("fitBse", frame_fit[4])
    define("fitEngineA", engine_fit[1])
    define("fitEngineB", thousands(engine_fit[3]))
    define("fitMaxResidual", f"{max(abs(float(r['residual ms'])) for r in fit_table):.1f}")

    misses = {(r["cell"].removeprefix("s4-"), float(r["D s"])): r["misses"] for r in deadline_table}
    for (cell, deadline), count in misses.items():
        define(macro_name("miss", cell, f"D{int(deadline)}"), count)
    for r in deadline_table:
        if r["time-sliced baseline"] and float(r["D s"]) == 5.0:
            cell = r["cell"].removeprefix("s4-")
            define(macro_name("vsBase", cell), r["frame p50 − baseline ms"])

    # Table: one row per cell (tenant 0), frame p50 / p99, engine p50, misses at D = 5 and 7 s.
    lines = [
        r"\begin{tabular}{@{}lrrrrr@{}}",
        r"\toprule",
        r"Setting (tenant 0) & SMs & p50 & p99 & \multicolumn{2}{c}{Misses / 60} \\",
        r" & & (s) & (s) & $D{=}5$\,s & $D{=}7$\,s \\",
        r"\midrule",
    ]
    for row in cells:
        cell = row["cell"].removeprefix("s4-")
        setting = row["setting"].replace("[", "").replace("]", "").replace(", saturating", ", busy")
        lines.append(
            f"{setting} & {row['SMs']} & {ms_to_s(row['frame p50 ms'])}"
            f" & {ms_to_s(row['frame p99 ms'])}"
            f" & {misses[(cell, 5.0)]} & {misses[(cell, 7.0)]} \\\\"
        )
        if cell == "n1-4sm":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cells_tex = "\n".join(lines)

    admit = [
        r"\begin{tabular}{@{}rrrr@{}}",
        r"\toprule",
        r"$D$ (s) & $b/(D-a)$ & SMs (2-SM chunks) & with $a,b{+}2\,$SE \\",
        r"\midrule",
    ]
    for r in admit_table:
        admit.append(
            f"{r['D s']} & {r['n ≥ b/(D − a)']} & {r['SMs in whole MPS chunks']}"
            f" & {r['SMs in whole chunks']} \\\\"
        )
    admit += [r"\bottomrule", r"\end{tabular}"]
    return macros, cells_tex, "\n".join(admit)


def cp_macros(text: str) -> list[str]:
    macros = []
    for line in text.splitlines():
        m = re.match(r"(\d+)/(\d+) \[([\d.]+), ([\d.]+)\]%", line)
        if m:
            name = macro_name("cp", m[1], "of", m[2])
            macros.append(f"\\newcommand{{\\{name}}}{{[{m[3]}, {m[4]}]\\%}}")
    return macros


def s2_table(prediction: str, compare: str | None) -> str:
    rows = [r for r in markdown_tables(prediction)[0] if r["Variant"] == "b"]
    measured = {}
    if compare:
        for r in markdown_tables(compare)[0]:
            name = r["cell"].replace("-", " ").replace("_", " ").lower()
            period = re.search(r"t(\d+(?:\.\d+)?)", name)
            if period:
                measured[period[1]] = r
    lines = [
        r"\begin{tabular}{@{}rcccc@{}}",
        r"\toprule",
        r"$T$ (s) & \multicolumn{2}{c}{Miss rate at $D{=}T$}"
        r" & \multicolumn{2}{c}{Overwritten / late} \\",
        r" & predicted & measured & predicted & measured \\",
        r"\midrule",
    ]
    for r in rows:
        got = measured.get(r["T (s)"])
        rate = f"{got['miss @ D=T']}" if got else r"\todo{S2}"
        counts = f"{got['overwritten']} / --" if got else r"\todo{S2}"
        rate_pred = r["Miss rate at D = T"].replace("%", r"\%")
        lines.append(
            f"{r['T (s)']} & {rate_pred} & {rate}"
            f" & {r['Overwritten']} / {r['Late (served, > D)']} & {counts} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--s2-compare", type=Path, help="harness.compare output for the S2 cells")
    args = parser.parse_args()

    digest = hashlib.sha256(S2_PREDICTION.read_bytes()).hexdigest()
    if digest != S2_PREDICTION_SHA256:
        raise SystemExit(f"s2-prediction.md changed after pre-registration: sha256 {digest}")

    macros, cells_tex, admit_tex = s4_outputs(S4.read_text())
    macros += cp_macros(CP.read_text())
    compare = args.s2_compare.read_text() if args.s2_compare else None

    OUT.mkdir(exist_ok=True)
    header = f"% Generated by make_tables.py from {S4.relative_to(REPO)}. Do not edit.\n"
    (OUT / "macros.tex").write_text(header + "\n".join(macros) + "\n")
    (OUT / "tab_s4.tex").write_text(header + cells_tex + "\n")
    (OUT / "tab_admit.tex").write_text(header + admit_tex + "\n")
    prediction_path = S2_PREDICTION.relative_to(REPO)
    s2_header = f"% Generated by make_tables.py. Predicted: {prediction_path} (variant b).\n"
    if not compare:
        s2_header += f"% Measured columns are placeholders. Produce them with: {S2_COMMANDS}\n"
    (OUT / "tab_s2.tex").write_text(s2_header + s2_table(S2_PREDICTION.read_text(), compare) + "\n")
    written = ", ".join(p.name for p in sorted(OUT.glob("*.tex")))
    print(f"wrote {written} in {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
