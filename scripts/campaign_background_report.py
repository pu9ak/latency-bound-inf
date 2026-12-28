"""Summarize observed GPU holders; never infer per-process compute from memory use."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from campaign_common import CAMPAIGN, write


def report(root):
    queue = json.loads((root / "queue.json").read_text())
    rows = []
    for row in queue["rows"]:
        for attempt in row["attempts"]:
            if attempt.get("background_policy") != "observe":
                continue
            directory = Path(attempt["directory"])
            samples = []
            source = directory / "background-activity.jsonl"
            if source.exists():
                samples = [json.loads(line) for line in source.read_text().splitlines()]
            owners, pids, memories = set(), set(), []
            for sample in samples:
                for pid, info in sample["holders"].items():
                    pids.add(pid)
                    if info.get("owner"):
                        owners.add(info["owner"])
                    try:
                        memories.append(float(info["description"].rsplit(",", 1)[1]))
                    except (ValueError, IndexError):
                        pass
            rows.append(
                dict(
                    order=int(row["order"]),
                    condition=row["condition"],
                    mode=row["mode"],
                    smoke=attempt["smoke"],
                    row_status=row["status"],
                    complete=attempt.get("complete", False),
                    directory=str(directory),
                    samples=len(samples),
                    samples_with_background=sum(bool(s["holders"]) for s in samples),
                    background_owners=";".join(sorted(owners)),
                    background_pids=";".join(sorted(pids)),
                    max_background_process_memory_mib=max(memories, default=None),
                    context_report=str(directory / "background-contexts.json")
                    if (directory / "background-contexts.json").exists()
                    else None,
                )
            )
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    with (out / "background-attempts.csv").open("w") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(
        protocol=queue.get("protocol"),
        statuses=dict(Counter(row["status"] for row in queue["rows"])),
        observed_attempts=len(rows),
        completed_measured_rows=sum(row["status"] == "complete" for row in queue["rows"]),
        attempts_with_background=sum(row["samples_with_background"] > 0 for row in rows),
        owners=sorted(
            {owner for row in rows for owner in row["background_owners"].split(";") if owner}
        ),
        limitations=[
            "One-second process-holder samples can miss brief activity.",
            "GPU memory allocation does not establish active computation.",
            "Device-wide utilization and counters are not per-process measurements.",
            "Changing background workload confounds isolation comparisons.",
            "Context residency, when captured, does not measure active SM cycles.",
        ],
    )
    write(out / "background-summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=CAMPAIGN)
    print(json.dumps(report(parser.parse_args().root)))
