# PR #22 partition checks on the Thor (2026-12-02)

**Question:** At the PR head, does the partition check give the exit status that the
controller documents? Does the harness make an MPS partition of the requested size?
Does a cell that does not fit write a skipped manifest?

**Answer:** Yes, on the 12-SM boot of the Thor. These are checks of the harness, not
latency results: no frame was sent to a model.

| Check | Output | Exit |
|---|---|---|
| `--check` on all 44 cells of `configs/space_multitenancy.toml` | 28 would run; 16 partitioned cells do not fit 12 SMs | 3 |
| a 7-SM cell and `s4-n1-6sm` | "[7] is not a whole number of chunks"; no cell was run | 1 |
| `s4-n1-20sm` | "needs 20 SMs, 12 are free" | 3 |
| `s4-n1-10sm`, `s4-n1-6sm`, `s4-n1-4sm` | partitions of [10], [6] and [4] SMs on a 12-SM GPU | 0 |
| private daemon, one 6-SM partition | `sms_verified` [6], `gpu_sms` 12, `sms_per_chunk` 2; no other MPS process before or after | — |
| real run of `s4-n1-20sm` | manifest `"skipped": "does_not_fit"`, 0 frames, `lspart` text, mask 17353 | 3 |

## Files

- `check-output/*.txt`: the command and its full output, with `exit=` on the last line.
- `check-output/device-state.txt`: boot time, power mode, power-gating mask (in force and
  for the next boot), GPU processes and load, and the code commit.
- `check-output/partition-6sm.txt`: `Mps.describe()` and raw `lspart` for one 6-SM partition.
- `manifests/s4-n1-20sm-20261202-152923.json`: the skipped cell's manifest, verbatim.
  `harness.collect` writes no rows for a skipped cell, so the CSV files are empty.
- `check-output/thor_check.sh`: the script that made all of the above.

## Conditions

- Code: commit `8ac211e`, copied with `git archive` to `~/lbi-pr22-8ac211e` (the Thor
  cannot reach GitHub). The copy has no `.git`, so `harness_commit` in the manifest is empty.
- Boot 2026-11-30 16:39, `nvpmodel` 120W, power-gating mask 17353: 12 SMs. The file for
  the next boot says 512, so a reboot changes the SM count.
- One labmate GPU process resident (17.9 GB), GPU load 0 %.

## Reproduce

In a copy of the code on the Thor, at the repository root, write the commit to `COMMIT`, then:

```bash
cp results/2026-12-02-pr22-partition-checks/check-output/thor_check.sh . && bash thor_check.sh
```

It writes to `/data/projects/rohan/runs/pr22-checks-<commit>/`.
