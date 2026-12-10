"""Keep/drop answer agreement between the build A/B cells, from requests.csv.

Run from the repository root:
    python3 results/2026-12-10-build-ab-20sm/command-output/answers.py
"""

import collections
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
rows = list(csv.DictReader(open(HERE / "requests.csv")))
cells = sorted({r["cell"] for r in rows}, key=lambda c: c[-6:])  # run order: by start time
answers = {c: {} for c in cells}
for r in rows:
    answers[r["cell"]][r["req_id"]] = (r["tile_id"], r["output_text"].strip().lower())
first = cells[0]
for c in cells:
    print(c, dict(collections.Counter(a for _, a in answers[c].values())))
for c in cells[1:]:
    same = sum(answers[c].get(i) == answers[first][i] for i in answers[first])
    print(f"{c} vs {first}: same tile and answer on {same} of {len(answers[first])}")
    for i in answers[first]:
        (tile, old), new = answers[first][i], answers[c].get(i, ("", ""))[1]
        if new != old:
            print(f"  req {i}: tile {tile}: {old} -> {new}")
