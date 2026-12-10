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
answers = {
    c: {r["req_id"]: (r["tile_id"], r["output_text"].strip().lower()) for r in rows if r["cell"] == c}
    for c in cells
}
first = cells[0]
for c in cells:
    print(c, dict(collections.Counter(a for _, a in answers[c].values())))
for c in cells[1:]:
    same = sum(answers[c].get(i) == answers[first][i] for i in answers[first])
    print(f"{c} vs {first}: same tile and answer on {same} of {len(answers[first])}")
    for i in answers[first]:
        if answers[c].get(i) != answers[first][i]:
            print(f"  req {i}: tile {answers[first][i][0]}: {answers[first][i][1]} -> {answers[c].get(i, ('', ''))[1]}")
