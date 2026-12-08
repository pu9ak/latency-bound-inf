# Input period and deadline misses on one tenant, rep1 on the 12-SM boot (S2 / Gate 3, #20, 2026-12-05)

**Question (#20, S2):** Alone, which periods can tenant 0 meet with D = T? T = 20, 5, 2 and 1.5 s,
60 scheduled frames each, D measured from the frame's tick, overwritten and unanswered frames count as misses.

**Answer (rep1, one repeat):** from [`command-output/compare.txt`](command-output/compare.txt):

| cell | misses at D = T | overwritten / late |
|---|---|---|
| s2-alone-T20 | 0 / 60 | 0 / 0 |
| s2-alone-T5 | 0 / 60 | 0 / 0 |
| s2-alone-T2 | 60 / 60 | 8 / 52 |
| s2-alone-T1.5 | 60 / 60 | 20 / 40 |

The periods bracket the change from 0% to 100% misses (Gate 3). A human still has to read the CDFs
(`figures/miss_vs_deadline.png`).

**Scored against the pre-registered prediction** ([`prediction.md`](prediction.md), a byte copy,
sha256 `481e7942…df3d4`): all four miss counts are as predicted, and the overwritten and late counts are
inside variant (b)'s range. The scoring table is `generated/tab_s2.tex` in the P4 draft (PR #38, not
merged), written by `make_tables.py --s2-compare`.

## Settings

- **Code:** tree `4576faa` (`deadline-harness` + the S1/S2 configs + the #26 fix + the `[tenancy]` config
  fix), copied to the Thor without `.git`, so `harness_commit` is empty in the manifests.
- **First attempt:** `/data/projects/rohan/runs/s2-gate3-12sm/rep1/` crashed before sending any frame, because a
  container cell had no `[tenancy]` section. It is not collected. These cells are the retry, `rep1-retry/`.
- **Config:** [`s2_gate3_12sm.toml`](s2_gate3_12sm.toml), copied from `configs/s2_gate3_12sm.toml` at `4576faa`
  (sha256 as in `cells.csv`). 20 warm-up frames, container placement, no neighbours, clock not pinned.
- **Device:** the same 12-SM boot as S1 and S4 (power-gating mask 17353). The Thor has since rebooted to
  20 SMs: do not compare these numbers with 20-SM runs.
- **Raw cells:** `/data/projects/rohan/runs/s2-gate3-12sm/rep1-retry/` on the Thor. `raw_dir` in `cells.csv` is
  the local scratch copy that `harness.collect` read.

## Reproduce

```bash
rsync -rt --no-perms jetson-thor:/data/projects/rohan/runs/s2-gate3-12sm/rep1-retry/ <scratch>/s2/
uv run python -m harness.collect <scratch>/s2/s2-* -o results/2026-12-05-s2-period
uv run python -m harness.compare results/2026-12-05-s2-period > results/2026-12-05-s2-period/command-output/compare.txt
# P4 draft only (PR #38):
uv run python control-folder/milestones/p4/make_tables.py --s2-compare results/2026-12-05-s2-period/command-output/compare.txt
```
