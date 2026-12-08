# Neighbour load and deadline misses, rep1 on the 12-SM boot (S1, #20, 2026-12-05)

**Question (#20, S1):** Do busy neighbours make tenant 0 late? Tenant 0 runs alone, then with two
neighbours that are busy all the time (saturating) or busy in bursts. The GPU is shared by
time-slicing or by [4, 4, 4] MPS partitions. D = 3 s; T = 10 s, so frames do not queue.

**Answer (rep1, one repeat, 60 frames per cell, D applied afterwards):** see
[`command-output/partition.txt`](command-output/partition.txt) (deadline check at D = 3 and 10 s) and
[`command-output/compare.txt`](command-output/compare.txt).

- Alone: 0 of 60 frames miss D = 3 s. With two neighbours, all 60 frames miss D = 3 s in all four
  cells. No frame misses D = T = 10 s, and no frame went unanswered.
- The two saturating cells match the same S4 cells
  ([`../2026-12-05-s4-partition-size`](../2026-12-05-s4-partition-size/)) to within about 10 ms (p50):
  saturating time-sliced 7134.4 against 7125.8 ms, saturating [4, 4, 4] 6541.9 against 6538.1 ms.

All numbers above are copied from those files and from the S4 `partition.txt`.

The "bursty" neighbours were busy for most of each cell (0.97 time-sliced, 0.99 [4, 4, 4], from their
request logs), so these cells do not test light load. That figure, and a post-hoc comparison with the S4
model t(n) = a + b/n, are in the P4 draft (PR #38, `control-folder/milestones/p4/command-output/s1_model.txt`),
which is not merged.

## Settings

- **Code:** tree `3c957b5` (local branch `run/s1-12sm`: `deadline-harness` + `configs/s1_12sm.toml` from
  `702d270` + the #26 fix), copied to `~/lbi-s1-3c957b5` on the Thor without `.git`, so
  `harness_commit` is empty in the manifests.
- **Config:** [`s1_12sm.toml`](s1_12sm.toml), copied from `configs/s1_12sm.toml` at `3c957b5` (sha256 as in `cells.csv`). Bursty neighbours send bursts of 5, one
  request per 3 s on average (`background_period_s`, `burst_size` in `cells.csv`).
- **Device:** the same 12-SM boot as S4 (power-gating mask 17353), 120 W, clock not pinned.
  The Thor has since rebooted to 20 SMs: do not compare these numbers with 20-SM runs.
- **Neighbours:** tenant 1 in `s1-n3-saturating-4sm` had one request error (`ReadError('')`, req 9,
  `requests.csv`). Tenant 0 had none.
- **Raw cells:** `/data/projects/rohan/runs/s1-12sm/rep1/` on the Thor. `raw_dir` in `cells.csv` is the
  local scratch copy that `harness.collect` read.

## Reproduce

```bash
rsync -rlt --no-perms --no-group jetson-thor:/data/projects/rohan/runs/s1-12sm/rep1/ <scratch>/s1/
uv run python -m harness.collect <scratch>/s1/s1-* -o results/2026-12-05-s1-neighbour-load
uv run python -m harness.compare results/2026-12-05-s1-neighbour-load > results/2026-12-05-s1-neighbour-load/command-output/compare.txt
uv run python -m harness.partition results/2026-12-05-s1-neighbour-load --deadline 3 --deadline 10 \
    > results/2026-12-05-s1-neighbour-load/command-output/partition.txt
```

The `sm_curve` figure that `harness.partition` writes was deleted: with one SM count, there is no curve.
