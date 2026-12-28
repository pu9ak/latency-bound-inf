"""Materialize the planned queue without starting GPU work."""

import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = list(csv.DictReader((args.plan_dir / "run-order.csv").open()))
    if [int(r["order"]) for r in rows] != list(range(1, 95)):
        raise ValueError("Expected 94 ordered campaign rows")
    for row in rows:
        row["status"] = "pending_implementation"
        row["attempts"] = []
        row["requirements"] = [
            "validated launcher", "resolved input hashes", "clock control",
            "fixed reference monitoring", "smoke and interruption checks",
        ]
        if row["mode"] == "nsys":
            row["requirements"].append("controller trace identity and context coverage")
        if row["condition"].startswith("P"):
            row["requirements"].append("independent CUDA partition count")
    for filename in ("plan.md", "run-order.csv", "pilot_check.py"):
        source = args.plan_dir / filename
        (args.out / filename).write_bytes(source.read_bytes())
    manifest = {
        "state": "prepared",
        "gpu_authorized": True,
        "base_revision": "b1bc160989d02383919a5c31e5dccf65076a6b86",
        "plan_sha256": hashlib.sha256((args.out / "plan.md").read_bytes()).hexdigest(),
        "rows": rows,
    }
    (args.out / "queue.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {len(rows)} rows at {args.out}; no jobs launched.")


if __name__ == "__main__":
    main()
