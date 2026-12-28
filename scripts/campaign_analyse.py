"""Audit completed rows and emit reportable tables without interim significance decisions."""

import argparse
import csv
import importlib.util
import itertools
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from campaign_common import CAMPAIGN, background_allowed, write


def table(path, rows):
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
            )


def score(ticks, shift=0, records=None):
    old, empty = 0, 0
    for tick in ticks:
        i = tick["tick"]
        if 26 <= i <= 250:
            anchor = 25 * ((i - 1) // 25)
            source = tick["observation"]
            if shift and records is not None:
                candidates = [
                    r
                    for r in records
                    if r["outcome"] == "ok"
                    and r["control_tick"] < i <= r["control_tick"] + 50
                    and (r["control_tick"] == 0 or r["t_usable"] + shift <= tick["scheduled"])
                ]
                source = max((r["control_tick"] for r in candidates), default=None)
            if source is None:
                empty += 1
            elif source < anchor:
                old += 1
    return dict(old_ticks=old, empty_ticks=empty, affected=old + empty)


def audit_dispatch(records, ticks):
    mismatches = []
    for tick in ticks:
        i = tick["tick"]
        candidates = [
            r
            for r in records
            if r["outcome"] == "ok"
            and r["control_tick"] < i <= r["control_tick"] + 50
            and (
                r["control_tick"] == 0
                or round(r["t_usable"] * 1e9) <= round(tick["scheduled"] * 1e9)
            )
        ]
        expected = max(candidates, key=lambda r: r["control_tick"], default=None)
        expected_request = expected["req_id"] if expected else None
        if expected_request != tick["request"]:
            mismatches.append(dict(tick=i, expected=expected_request, observed=tick["request"]))
    return mismatches


def paired_p(blocks0, blocks1, kind):
    def stat(a, b):
        if kind == "p99":
            return float(
                np.quantile(np.concatenate(b), 0.99) - np.quantile(np.concatenate(a), 0.99)
            )
        return float(np.mean([float(y) - float(x) for x, y in zip(a, b, strict=True)]))

    observed = stat(blocks0, blocks1)
    null = []
    for bits in itertools.product((0, 1), repeat=10):
        a, b = [], []
        for x, y, bit in zip(blocks0, blocks1, bits, strict=True):
            a.append(y if bit else x)
            b.append(x if bit else y)
        null.append(stat(a, b))
    return dict(
        estimate=observed,
        p=sum(abs(x) >= abs(observed) - 1e-10 for x in null) / len(null),
        permutations=len(null),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN)
    args = parser.parse_args()
    root = args.root
    queue = json.loads((root / "queue.json").read_text())
    observational = background_allowed(queue)
    scope = "background-observational" if observational else "controlled-isolation"
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location("pilot", root / "pilot_check.py")
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    request_rows, dispatch_rows, attempt_rows, summary, scores, audit_rows = [], [], [], [], {}, []
    grouped = defaultdict(dict)
    cells = {}
    kernel_rows = []
    for row in queue["rows"]:
        for attempt in row["attempts"]:
            attempt_rows.append(dict(order=row["order"], condition=row["condition"], **attempt))
        if row["status"] != "complete":
            continue
        accepted = [a for a in row["attempts"] if a.get("complete") and not a["smoke"]]
        if len(accepted) != 1:
            raise RuntimeError("Expected exactly one accepted timing attempt")
        directory = Path(accepted[0]["directory"])
        manifest = json.loads((directory / "manifest.json").read_text())
        if row["mode"] == "nsys" and (directory / "kernel_matches.csv").exists():
            kernel_rows.extend(list(csv.DictReader((directory / "kernel_matches.csv").open())))
        condition, block = row["condition"], int(row["block"])
        for tenant in range(len(manifest["tenants"])):
            records = [
                json.loads(line)
                for line in (directory / f"tenant-{tenant}/records.jsonl").read_text().splitlines()
            ]
            ticks = json.loads((directory / f"tenant-{tenant}/control_ticks.json").read_text())
            common = dict(
                order=int(row["order"]),
                block=block,
                condition=condition,
                tenant=tenant,
                mode=row["mode"],
                run_id=manifest["run_id"],
                evidence_scope=scope,
                protocol_id=queue.get("protocol", {}).get("id", "strict-isolation-v1"),
            )
            if condition.startswith("B"):
                mismatches = audit_dispatch(records, ticks)
                audit_rows.append(dict(**common, checked_ticks=len(ticks), mismatches=mismatches))
                if mismatches:
                    raise RuntimeError(f"Dispatch oracle disagrees for {common}")
                if row["mode"] == "timing":
                    scores[condition, block] = score(ticks)
            if row["mode"] == "timing":
                cells[condition, block, tenant] = records
            for r in records:
                valid = r["outcome"] == "ok" and r["t_usable"] is not None
                miss = r["deadline"] is not None and (not valid or r["t_usable"] > r["deadline"])
                engine = (
                    (r["t_engine_ready"] - r["t_engine_submit"]) * 1000
                    if valid and r["t_engine_ready"] is not None
                    else None
                )
                app = (r["t_usable"] - r["t_scheduled"]) * 1000 if valid else None
                use = next((t for t in ticks if t["request"] == r["req_id"]), None)
                request_rows.append(
                    dict(
                        common,
                        **r,
                        engine_ms=engine,
                        application_ms=app,
                        missed=miss,
                        first_use_tick=use["tick"] if use else None,
                        first_use_margin_ms=(use["scheduled"] - r["t_usable"]) * 1000
                        if use and r["t_usable"] is not None
                        else None,
                        refill_slack_ms=(r["deadline"] - r["t_usable"]) * 1000
                        if r["deadline"] is not None and r["t_usable"] is not None
                        else None,
                    )
                )
                if row["mode"] == "timing" and r["control_tick"] != 0:
                    for interval, value in (("engine", engine), ("application", app)):
                        if value is not None:
                            key = (condition, tenant, interval)
                            grouped[key].setdefault(block, []).append(value)
            for tick in ticks:
                age = tick["dispatch"] - tick["source_time"] if tick["source_time"] else None
                dispatch_rows.append(dict(common, **tick, age_s=age))
    for (condition, tenant, interval), blocks in grouped.items():
        if len(blocks) < 2:
            continue
        summary.append(
            dict(condition=condition, tenant=tenant, interval=interval, **ref.tail_profile(blocks))
        )
    pairs_rows, tail_contrasts = [], []
    rng = np.random.default_rng(20261225)
    for before, after in (
        ("A0", "A1"),
        ("P0", "P1"),
        ("A0", "P0"),
        ("A1", "P1"),
        ("BC", "BM"),
        ("B0", "BC"),
        ("B0", "BM"),
    ):
        for interval in ("engine", "application"):
            before_blocks, after_blocks = {}, {}
            complete_match = True
            for block in range(10):
                left = cells.get((before, block, 0), [])
                right = cells.get((after, block, 0), [])

                def key(r):
                    return (
                        r["tile_id"],
                        r["control_tick"],
                        r["req_id"] if r["control_tick"] is None else None,
                    )

                a = {key(r): r for r in left if r["control_tick"] != 0}
                b = {key(r): r for r in right if r["control_tick"] != 0}
                if not a or a.keys() != b.keys():
                    complete_match = False
                start, end = (
                    ("t_engine_submit", "t_engine_ready")
                    if interval == "engine"
                    else ("t_scheduled", "t_usable")
                )
                matched = []
                for k in a.keys() | b.keys():
                    x, y = a.get(k), b.get(k)
                    valid = all(
                        r and r["outcome"] == "ok" and r[start] is not None and r[end] is not None
                        for r in (x, y)
                    )
                    if valid:
                        matched.append((k, 1000 * (x[end] - x[start]), 1000 * (y[end] - y[start])))
                    else:
                        complete_match = False
                        pairs_rows.append(
                            dict(
                                control=before,
                                treatment=after,
                                block=block,
                                interval=interval,
                                input_key=k,
                                matched=False,
                            )
                        )
                if len(matched) < 2:
                    complete_match = False
                    continue
                ratio = statistics.median(y / x for _, x, y in matched)
                before_blocks[block] = [x for _, x, _ in matched]
                after_blocks[block] = [y for _, _, y in matched]
                for k, x, y in matched:
                    pairs_rows.append(
                        dict(
                            control=before,
                            treatment=after,
                            block=block,
                            interval=interval,
                            input_key=k,
                            matched=True,
                            control_ms=x,
                            treatment_ms=y,
                            predicted_ms=ratio * x,
                            residual_ms=y - ratio * x,
                            flag=y - ratio * x > 20,
                            fitted_ratio=ratio,
                        )
                    )
            if not complete_match or len(before_blocks) != 10:
                continue
            result = ref.paired_tail(before_blocks, after_blocks)
            leaves = [
                ref.paired_tail(
                    {b: x for b, x in before_blocks.items() if b != omitted},
                    {b: x for b, x in after_blocks.items() if b != omitted},
                )
                for omitted in range(10)
            ]
            boot = []
            # Paired episode/start draws retain within-start dependence.
            for _ in range(10000):
                draw = rng.integers(0, 10, 10)
                stat = ref.paired_tail(
                    {i: before_blocks[int(b)] for i, b in enumerate(draw)},
                    {i: after_blocks[int(b)] for i, b in enumerate(draw)},
                )
                boot.append([stat["delta_p99_ms"], stat["excess_ms"]])
            bounds = np.quantile(boot, [0.025, 0.975], axis=0)
            tail_contrasts.append(
                dict(
                    control=before,
                    treatment=after,
                    interval=interval,
                    **result,
                    delta_p99_ci_ms=bounds[:, 0].tolist(),
                    excess_ci_ms=bounds[:, 1].tolist(),
                    leave_one_out_delta_p99_ms=[r["delta_p99_ms"] for r in leaves],
                    leave_one_out_excess_ms=[r["excess_ms"] for r in leaves],
                )
            )
    tests = []
    # No interim primary tests. Each comparison waits for all ten independent blocks.
    for experiment, before, after in () if observational else ((1, "A0", "A1"), (3, "P0", "P1")):
        a = grouped.get((before, 0, "engine"), {})
        b = grouped.get((after, 0, "engine"), {})
        if set(a) == set(b) == set(range(10)) and all(
            len(a[i]) == len(b[i]) == 10 for i in range(10)
        ):
            tests.append(
                dict(
                    experiment=experiment,
                    contrast=after + "-" + before,
                    units="ms",
                    **paired_p([a[i] for i in range(10)], [b[i] for i in range(10)], "p99"),
                )
            )
    if not observational and all((c, i) in scores for c in ("BM", "BC") for i in range(10)):
        differences = np.array(
            [scores["BM", i]["affected"] - scores["BC", i]["affected"] for i in range(10)]
        )
        draws = rng.integers(0, 10, (10000, 10))
        interval = np.quantile(differences[draws].mean(axis=1), [0.025, 0.975]).tolist()
        tests.append(
            dict(
                experiment=2,
                contrast="BM-BC",
                units="affected ticks per episode",
                paired_ci95=interval,
                **paired_p(
                    [scores["BC", i]["affected"] for i in range(10)],
                    [scores["BM", i]["affected"] for i in range(10)],
                    "mean",
                ),
            )
        )
    if len(tests) == 3:
        running = 0.0
        for rank, result in enumerate(sorted(tests, key=lambda t: t["p"])):
            running = max(running, min(1.0, result["p"] * (3 - rank)))
            result["holm_p"] = running
    for collection in (summary, pairs_rows, tail_contrasts, kernel_rows, attempt_rows):
        for item in collection:
            item["evidence_scope"] = scope
    table(out / "requests.csv", request_rows)
    table(out / "dispatches.csv", dispatch_rows)
    table(out / "attempts.csv", attempt_rows)
    table(out / "tail_summary.csv", summary)
    table(out / "tail_pairs.csv", pairs_rows)
    table(out / "tail_contrasts.csv", tail_contrasts)
    table(out / "kernel_matches.csv", kernel_rows)
    kernel_pairs = []
    for before, after in (("A0", "A1"), ("P0", "P1"), ("BC", "BM"), ("K24", "K28")):

        def kernel_key(k):
            return tuple(
                k[name]
                for name in (
                    "round",
                    "tenant",
                    "input_id",
                    "kernel",
                    "shape",
                    "stream_role",
                    "ordinal",
                )
            )

        left = {
            kernel_key(k): k for k in kernel_rows if k["condition"] == before and k["tenant"] == "0"
        }
        right = {
            kernel_key(k): k for k in kernel_rows if k["condition"] == after and k["tenant"] == "0"
        }
        for key in left.keys() | right.keys():
            a, b = left.get(key), right.get(key)
            kernel_pairs.append(
                dict(
                    control=before,
                    treatment=after,
                    identity=key,
                    matched=bool(a and b),
                    wall_difference_ms=float(b["wall_ms"]) - float(a["wall_ms"])
                    if a and b
                    else None,
                    resident_difference_ms=float(b["context_resident_ms"])
                    - float(a["context_resident_ms"])
                    if a and b and a["context_resident_ms"] and b["context_resident_ms"]
                    else None,
                )
            )
    table(out / "kernel_pairs.csv", kernel_pairs)
    table(out / "contrasts.csv", tests)
    table(
        out / "dispatch_scores.csv",
        [dict(condition=c, block=b, **v) for (c, b), v in scores.items()],
    )
    write(out / "dispatch-audit.json", audit_rows)
    write(
        out / "summary.json",
        dict(
            complete_rows=sum(r["status"] == "complete" for r in queue["rows"]),
            total_rows=len(queue["rows"]),
            primary_tests=tests,
            evidence_scope=scope,
            protocol=queue.get("protocol", {}),
            note=(
                "Original isolation primary tests withheld: uncontrolled background workload. "
                "Paired contrasts describe this shared-machine collection and do not "
                "identify the effect of the background job."
                if observational
                else "No primary test is run until all ten blocks of that comparison exist."
            ),
        ),
    )
    if observational:
        from campaign_background_report import report

        report(root)
    print(
        json.dumps(
            dict(
                completed=sum(r["status"] == "complete" for r in queue["rows"]),
                primary_tests=len(tests),
            )
        )
    )
    if request_rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        comparisons = [(1, ["A0", "A1"]), (2, ["B0", "BC", "BM"]), (3, ["A0", "A1", "P0", "P1"])]
        for experiment, labels in comparisons:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for condition in labels:
                rows = [
                    r
                    for r in request_rows
                    if r["condition"] == condition
                    and r["tenant"] == 0
                    and r["mode"] == "timing"
                    and r["control_tick"] != 0
                    and r["engine_ms"] is not None
                ]
                if not rows:
                    continue
                values = np.sort([r["engine_ms"] for r in rows])
                axes[0].step(
                    values,
                    1 - np.arange(1, len(values) + 1) / len(values),
                    where="post",
                    label=condition,
                )
                for r in rows:
                    axes[1].scatter(
                        r["block"],
                        r["engine_ms"],
                        s=8,
                        alpha=0.4,
                        label=condition if r is rows[0] else None,
                    )
            axes[0].set(xlabel="Engine latency (ms)", ylabel="Fraction exceeding latency")
            axes[1].set(xlabel="Independent start", ylabel="Engine latency (ms)")
            if observational:
                fig.suptitle("Shared machine: uncontrolled background activity")
            for ax in axes:
                if ax.get_legend_handles_labels()[0]:
                    ax.legend()
            fig.tight_layout()
            fig.savefig(out / f"experiment-{experiment}.png", dpi=160)
            plt.close(fig)
        if kernel_rows:
            fig, ax = plt.subplots(figsize=(8, 4))
            for condition in sorted({r["condition"] for r in kernel_rows}):
                data = [
                    float(r["wall_ms"])
                    for r in kernel_rows
                    if r["condition"] == condition and r["tenant"] == "0"
                ]
                ax.scatter([condition] * len(data), data, s=4, alpha=0.3)
            ax.set(ylabel="Kernel wall span (ms)", title="Diagnostic launches; includes waiting")
            fig.tight_layout()
            fig.savefig(out / "experiment-4.png", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    main()
