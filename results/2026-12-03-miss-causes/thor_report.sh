#!/bin/bash
# Issue #5 evidence: the miss-cause report on three saved cells, at the commit in ./COMMIT.
# Run on the Thor from a copy of the code (repository root). Reads the cells, writes only under $R.
cd "$(dirname "$0")" || exit 1
export PATH=$HOME/.local/bin:$PATH
RUNS=/data/projects/rohan/runs
R=$RUNS/miss-causes-$(cat COMMIT)
mkdir -p "$R/report-output"
CELLS=(
  space-multitenancy-v1/q-n1-alone-20261119-151449
  pr-checks-20261130/s4-n1-4sm-20261130-202225
  space-multitenancy-v1/smoke-3-partitioned-bursty-20261119-150538
)
for cell in "${CELLS[@]}"; do
  name=$(basename "$cell")
  {
    echo "\$ uv run python -m harness.report $RUNS/$cell --figures $R/figures/$name --misses $R/report-output/$name-misses.csv"
    uv run python -m harness.report "$RUNS/$cell" --figures "$R/figures/$name" --misses "$R/report-output/$name-misses.csv"
    echo "exit=$?"
  } > "$R/report-output/$name.txt" 2>&1
done
(cd "$RUNS" && sha256sum $(for c in "${CELLS[@]}"; do ls "$c"/{manifest.json,records.jsonl,power.csv,gpu_util.csv,background-*.jsonl} 2>/dev/null; done)) > "$R/raw.sha256"
echo "code: $(cat COMMIT)" > "$R/code.txt"
