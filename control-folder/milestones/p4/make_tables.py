"""Write the P4 report's tables and number macros from repo outputs, so no number is typed by hand.

Inputs (all in the repository):
- results/2026-12-05-s4-partition-size/command-output/partition.txt (harness.partition)
- p4/command-output/cp_bounds.txt (Clopper-Pearson, harness/bounds.py @ ce224a1)
- p4/command-output/s2-prediction.md (frozen S2 prediction, sha256 checked)
- results/2026-12-05-s1-neighbour-load/{command-output/partition.txt, requests.csv} (S1)
- optional: --s2-compare FILE, harness.compare output for the S2 cells (measured columns)

Outputs: control-folder/milestones/p4/generated/*.tex

    uv run python control-folder/milestones/p4/make_tables.py \
        [--s2-compare results/<s2>/command-output/compare.txt]
"""

import argparse
import csv
import hashlib
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
S4 = REPO / "results/2026-12-05-s4-partition-size/command-output/partition.txt"
S1_FOLDER = REPO / "results/2026-12-05-s1-neighbour-load"
S1 = S1_FOLDER / "command-output/partition.txt"
S1_MODEL = HERE / "command-output/s1_model.txt"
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


def spread(cell: str) -> str:
    """'21 (20–21)' -> '20--21'; '8 (8–8)' -> '8'; '0' -> '0' (the 5-95% range, or one value)."""
    m = re.match(r"\d+ \((\d+)–(\d+)\)", cell)
    if not m:
        return cell
    return m[1] if m[1] == m[2] else f"{m[1]}--{m[2]}"


def s2_outputs(prediction: str, compare: str | None, requests: list[dict[str, str]] | None):
    """S2 table (prediction, variant b, against measurement) and S2 macros.

    Measured counts come from harness.compare's "misses by cause" column
    (overwritten/queued/slow_service/unknown): late = the last three. Median service is
    t_last_token - t_send over tenant 0's answered frames, from the results folder's
    requests.csv. Cells are matched by their "-T<period>" suffix (s2-alone-T1.5).
    """
    predicted = {(r["T (s)"], r["Variant"]): r for r in markdown_tables(prediction)[0]}
    measured, service = {}, {}
    if compare:
        for r in markdown_tables(compare)[0]:
            measured[r["cell"].rsplit("-T", 1)[1]] = r
    for r in requests or []:
        if r["tenant"] == "0" and r["outcome"] == "ok":
            period = r["cell"].split("-T", 1)[1].split("-", 1)[0]
            service.setdefault(period, []).append(float(r["t_last_token"]) - float(r["t_send"]))

    macros = []
    lines = [
        r"\begin{tabular}{@{}rcccccc@{}}",
        r"\toprule",
        r"$T$ & \multicolumn{2}{c}{Misses / 60} & \multicolumn{2}{c}{Overwritten / late}"
        r" & \multicolumn{2}{c}{Median service (s)} \\",
        r"(s) & pred. & meas. & pred.\ (b) & meas. & pred.\ (b) & meas. \\",
        r"\midrule",
    ]
    for period in ("20", "5", "2", "1.5"):
        b = predicted[(period, "b")]
        rate = b["Miss rate at D = T"].rstrip("%")
        predicted_misses = f"{int(rate) * 60 // 100}"
        got = measured.get(period)
        if got:
            causes = [int(c) for c in got["misses by cause"].split("/")]
            misses = f"{sum(causes)}"
            counts = f"{causes[0]} / {sum(causes[1:])}"
            name = macro_name("sTwo", period.replace(".", "p"))
            macros += [
                f"\\newcommand{{\\{name}Overwritten}}{{{causes[0]}}}",
                f"\\newcommand{{\\{name}Late}}{{{sum(causes[1:])}}}",
                f"\\newcommand{{\\{name}LatencyPfifty}}{{{ms_to_s(got['p50 ms'])}}}",
            ]
        else:
            misses = counts = r"\todo{S2}"
        times = sorted(service.get(period, []))
        median = f"{statistics.median(times):.3f}" if times else r"\todo{S2}"
        name = macro_name("sTwo", period.replace(".", "p"))
        if times:
            macros.append(f"\\newcommand{{\\{name}Service}}{{{median}}}")
        for variant in ("a", "b"):
            value = predicted[(period, variant)]["Median service (s)"]
            latency = predicted[(period, variant)]["Median latency of served frames (s)"]
            macros.append(f"\\newcommand{{\\{name}PredLatency{variant.upper()}}}{{{latency}}}")
            macros.append(f"\\newcommand{{\\{name}PredService{variant.upper()}}}{{{value}}}")
        ranges = f"{spread(b['Overwritten'])} / {spread(b['Late (served, > D)'])}"
        lines.append(
            f"{period} & {predicted_misses} & {misses} & {ranges} & {counts}"
            f" & {b['Median service (s)']} & {median} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular}"]
    return macros, "\n".join(lines)


def busy_fraction(intervals: list[tuple[float, float]], start: float, end: float) -> float:
    """Share of [start, end] covered by the union of intervals."""
    covered, reach = 0.0, start
    for low, high in sorted(intervals):
        low, high = max(low, reach), min(high, end)
        if high > low:
            covered += high - low
            reach = high
    return covered / (end - start)


def neighbour_duty(requests: list[dict[str, str]], cell: str) -> tuple[float, float]:
    """Mean busy fraction of the two neighbours: over tenant 0's whole cell, and during its frames.

    A neighbour is busy from a request's t_send to its t_last_token (to t_send of the next
    request if the request failed without an answer, which this cell has at most once).
    """
    rows = [r for r in requests if r["cell"] == cell]
    frames = [(float(r["t_send"]), float(r["t_last_token"])) for r in rows if r["tenant"] == "0"]
    start, end = min(f[0] for f in frames), max(f[1] for f in frames)
    whole, during = [], []
    for tenant in ("1", "2"):
        busy = [
            (float(r["t_send"]), float(r["t_last_token"]))
            for r in rows
            if r["tenant"] == tenant and r["t_last_token"]
        ]
        whole.append(busy_fraction(busy, start, end))
        during.append(sum(busy_fraction(busy, a, b) for a, b in frames) / len(frames))
    return sum(whole) / 2, sum(during) / 2


def s1_outputs(s1_text: str, s4_text: str, requests: list[dict[str, str]]):
    """S1 table, S1 macros and the post-hoc model comparison against the S4 fit."""
    s1_tables = markdown_tables(s1_text)
    cells, deadline_table = s1_tables[0], s1_tables[-1]  # cell table first, deadline check last
    s4_cells, s4_fit = markdown_tables(s4_text)[:2]
    fitted = {r["SMs"]: float(r["fitted"]) for r in s4_fit}  # frame-time fit, per SM count
    s4_p50 = {r["cell"]: float(r["frame p50 ms"]) for r in s4_cells}
    misses = {(r["cell"], float(r["D s"])): r["misses"] for r in deadline_table}
    raw_cell = {r["cell"].rsplit("-2026", 1)[0]: r["cell"] for r in requests}

    macros, table, model, report = [], [], [], []
    table += [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Neighbours, sharing & p50 & p99 & \multicolumn{2}{c}{Misses / 60} \\",
        r" & (s) & (s) & $D{=}3$\,s & $D{=}10$\,s \\",
        r"\midrule",
    ]
    model += [
        r"\begin{tabular}{@{}lrrrr@{}}",
        r"\toprule",
        r"Neighbours, sharing & model & model & S1 & S4 \\",
        r" & & (s) & p50 (s) & p50 (s) \\",
        r"\midrule",
    ]
    repeat_of = {
        "s1-n1-alone": "s4-n1-alone",
        "s1-n3-saturating-timeslice": "s4-n3-timeslice-busy",
        "s1-n3-saturating-4sm": "s4-n3-4-4-4-busy",
    }
    for row in cells:
        cell, p50 = row["cell"], float(row["frame p50 ms"])
        short = cell.removeprefix("s1-")
        label = (
            "none (alone)"
            if short == "n1-alone"
            else short.removeprefix("n3-")
            .replace("-timeslice", ", time-sliced")
            .replace("-4sm", ", MPS 4/4/4")
            .replace("saturating", "busy")
        )
        table.append(
            f"{label} & {ms_to_s(row['frame p50 ms'])} & {ms_to_s(row['frame p99 ms'])}"
            f" & {misses[(cell, 3.0)]} & {misses[(cell, 10.0)]} \\\\"
        )
        macros.append(
            f"\\newcommand{{\\{macro_name('sOne', short, 'p50')}}}{{{ms_to_s(str(p50))}}}"
        )
        for deadline in (3.0, 10.0):
            name = macro_name("sOne", short, "miss", f"D{int(deadline)}")
            macros.append(f"\\newcommand{{\\{name}}}{{{misses[(cell, deadline)]}}}")
        if short == "n1-alone":
            whole = during = 0.0
            formula, predicted = "$t(12)$", fitted["12"]
        else:
            whole, during = neighbour_duty(requests, raw_cell[cell])
        if short == "n1-alone":
            pass
        elif "4sm" in short:
            formula, predicted = "$t(4)$", fitted["4"]
        elif "saturating" in short:
            formula, predicted = "$3\\,t(12)$", 3 * fitted["12"]
        else:
            formula, predicted = (
                f"$t(12)(1{{+}}2\\times{during:.2f})$",
                fitted["12"] * (1 + 2 * during),
            )
        error = p50 - predicted
        repeat = s4_p50.get(repeat_of.get(cell, ""))
        model.append(
            f"{label} & {formula} & {predicted / 1000:.2f} & {p50 / 1000:.2f}"
            f" & {f'{repeat / 1000:.2f}' if repeat else '--'} \\\\"
        )
        tag = macro_name("sOne", short)
        macros += [
            f"\\newcommand{{\\{tag}Model}}{{{predicted / 1000:.2f}}}",
            f"\\newcommand{{\\{tag}Error}}{{{error:+.0f}}}",
            f"\\newcommand{{\\{tag}Duty}}{{{whole:.2f}}}",
            f"\\newcommand{{\\{tag}DutyDuring}}{{{during:.2f}}}",
        ]
        report.append(
            f"{cell}: model {formula} = {predicted:.1f} ms, measured p50 {p50:.1f} ms,"
            f" error {error:+.1f} ms; neighbour duty {whole:.3f} (whole cell),"
            f" {during:.3f} (during tenant-0 frames)"
            + (f"; S4 repeat {repeat_of[cell]} p50 {repeat:.1f} ms" if repeat else "")
        )
    for lines in (table, model):
        lines += [r"\bottomrule", r"\end{tabular}"]
    report.insert(0, f"S4 fit, frame time: t(12) = {fitted['12']} ms, t(4) = {fitted['4']} ms")
    return macros, "\n".join(table), "\n".join(model), "\n".join(report)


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
    s2_requests = None
    if args.s2_compare:
        with open(args.s2_compare.parent.parent / "requests.csv") as f:
            s2_requests = list(csv.DictReader(f))
    s2_macros, s2_tex = s2_outputs(S2_PREDICTION.read_text(), compare, s2_requests)
    with open(S1_FOLDER / "requests.csv") as f:
        requests = list(csv.DictReader(f))
    s1_macros, s1_tex, model_tex, model_report = s1_outputs(
        S1.read_text(), S4.read_text(), requests
    )
    macros += s1_macros

    OUT.mkdir(exist_ok=True)
    header = f"% Generated by make_tables.py from {S4.relative_to(REPO)}. Do not edit.\n"
    (OUT / "macros.tex").write_text(header + "\n".join(macros + s2_macros) + "\n")
    (OUT / "tab_s4.tex").write_text(header + cells_tex + "\n")
    (OUT / "tab_admit.tex").write_text(header + admit_tex + "\n")
    s1_header = f"% Generated by make_tables.py from {S1.relative_to(REPO)}. Do not edit.\n"
    (OUT / "tab_s1.tex").write_text(s1_header + s1_tex + "\n")
    model_header = (
        f"% Generated by make_tables.py from {S1_FOLDER.relative_to(REPO)} and the S4 fit."
        " Post hoc, not pre-registered.\n"
    )
    (OUT / "tab_s1_model.tex").write_text(model_header + model_tex + "\n")
    S1_MODEL.write_text(
        "# S1 against the S4 model, post hoc (written by make_tables.py, not pre-registered)\n"
        + model_report
        + "\n"
    )
    prediction_path = S2_PREDICTION.relative_to(REPO)
    s2_header = f"% Generated by make_tables.py. Predicted: {prediction_path} (variant b).\n"
    if not compare:
        s2_header += f"% Measured columns are placeholders. Produce them with: {S2_COMMANDS}\n"
    (OUT / "tab_s2.tex").write_text(s2_header + s2_tex + "\n")
    written = ", ".join(p.name for p in sorted(OUT.glob("*.tex")))
    print(f"wrote {written} in {OUT.relative_to(REPO)}")


if __name__ == "__main__":
    main()
