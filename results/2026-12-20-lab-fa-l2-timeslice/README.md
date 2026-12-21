# Lab trial 1: flash_attn_tile's L2 hit rate under time-slicing (#43 step 9, #17 LAB)

**Question** (pre-registered in [`lab/fa-l2-timeslice.toml`](../../lab/fa-l2-timeslice.toml),
commit `dc4a137`, before any run of the two control cells): under time-slicing with two busy
neighbours, tenant 0's `flash_attn_tile` L2 hit rate falls from about 97% to about 91%. Is that
because the neighbours' data evicts tenant 0's ("data"), or because being time-sliced disturbs
L2 whatever the neighbours touch ("switch")?

**Answer: mixed, by the registered rule (neither "data" nor "switch").** In plain words:
neighbours that keep the GPU busy but read and write no memory still lower tenant 0's hit rate
from about 97% to 93.5%, about half of the drop that busy llama-server neighbours cause (to
90.6%). So being time-sliced costs L2 hits by itself, and the neighbours' data costs about as
much again. One idle-neighbour repeat came out low (93.7%) and pulls that condition's mean just
below its registered range; it probably overlapped another user's GPU batch (below).

L2 hit rate of `flash_attn_tile<72, 72, 32, 1, false>` (vision encoder attention, first launch),
Nsight Compute, no cache flush, 3 repeats per condition in a seeded random order
([`result.txt`](command-output/result.txt), [`result.json`](result.json)):

| Condition | Cell | Repeats (%) | Mean (%) |
|---|---|---|---|
| treatment: two busy llama-server neighbours | `fg-n3-timeslice-busy` | 90.74, 90.92, 90.11 | 90.59 |
| control-idle: neighbours resident, no requests | `fg-n3-timeslice-idle` | 97.14, **93.71**, 97.11 | 95.99 |
| control-compute: neighbours busy, no memory traffic | `fg-n3-timeslice-compute` | 93.75, 93.12, 93.55 | 93.47 |

| Pre-registered prediction | Registered | Value | Verdict |
|---|---|---|---|
| P1 treatment repeats the earlier value (91.0, 91.5) | 89.5 to 93.0 | 90.59 | met |
| P2 idle neighbours leave it at the alone value | 96.0 to 98.5 | 95.99 | **not met** (by 0.01) |
| P3 busy neighbours lower it: idle - treatment | at least 3.0 | 5.40 | met |
| P4 data: compute - treatment | at least 3.0 | 2.88 | **not met** |
| P5 data: compute - idle | -1.0 to 1.0 | -2.51 | **not met** |

Decision rule (registered): "data" needs P3, P4 and P5; "switch" needs P3 and compute - treatment
at most 1.0. Neither holds: **mixed**. P2 failing means the idle condition did not fully repeat
the earlier alone value; that is reported, not explained away.

## What else the runs show

- **The neighbours did what each cell says, in every repeat.** Compute neighbours ran 5,397 to
  5,443 kernels each over 292-295 s, 0 errors; llama-server neighbours answered 83 requests each
  over 279-285 s, 0 errors; idle neighbours sent nothing ([`runs/*/background-*.jsonl`](runs/)).
  The compute neighbour touches no global memory (ADR: 0 records,
  [2026-12-20-adr-replay](../2026-12-20-adr-replay/README.md)).
- **Within a condition the repeats agree** to within 0.81 points (treatment 90.11-90.92, compute
  93.12-93.75, idle 97.11-97.14 apart from the one low repeat).

## Another GPU user during the trial

User yihan's automated Nsight Compute batch (`batch.py`, running since 01:43) started new
profiles on this GPU during the trial; the harness wrap-up Claude session reported it at about
05:03 (it saw a new profile every 15-25 s from at least 05:03).

- The 20 s preflight before each repeat saw 81% and 83% GPU load before control-idle repeat 3
  (04:42) and treatment repeat 1 (04:50): those two repeats started on a busy GPU. Their values
  (97.14 and 90.74) are in line with their conditions' other repeats.
- The low idle repeat (repeat 2, 05:01-05:04, 93.71) had a quiet preflight (3%), but falls in the
  window where the batch was reported active; the GPU process log started only at 05:05, so the
  overlap is likely but not shown.
- From 05:05 to 05:22 (runs 6 to 9) the log ([`gpu-processes.csv`](gpu-processes.csv), every 2 s,
  1,332 samples) shows only the trial's own processes, apart from one sample at 05:14:16 (pid
  2474541, 150 MiB) whose process ended before its owner could be read; it fits the start of one
  of the trial's own llama-mtmd-cli replay passes, but is unidentified.

**Proposed amendment (not run; needs Pulak's OK):** repeat control-idle 3 times more on a GPU
with no other user, committed as an amendment before the runs, and report both. The registered
result above stands as it is.

## How it was measured

- Runner: [`visualizer/lab.py`](../../visualizer/lab.py) (refuses an uncommitted trial; all 9
  runs recorded commit `dc4a137`), each run `visualizer.capture --ncu-into <container> --cell
  <cell> --ncu-mode warm --ncu-plan plan.json` as root: Nsight Compute 2026.1.1, application
  replay, cache control none, clock control none, on llama-mtmd-cli (one frame, same build,
  model, image and prompt as the server), 20 SMs, default clock governor.
- Scope: time-sliced, so the counters cover the GPU while tenant 0's context holds it.
- Order (seed 20261220): idle r3, compute r2, treatment r1, compute r1, idle r2, idle r1,
  treatment r3, compute r3, treatment r2; 04:42-05:22 EST 2026-12-20 ([`run.log`](command-output/run.log)).
- A functional test of the compute cell ran at 04:36 into a separate container
  (`20261220-labtest-container`), after the registration; it is not trial data.
- Still to do for this trial: the debugger step (`[debug]` in the trial file, CUDA-GDB on one
  warp's first global loads, `visualizer/dbg.py`), on a quiet GPU.

## Files

| file | what |
|---|---|
| [`trial.toml`](trial.toml) | the trial file as run (same as `lab/fa-l2-timeslice.toml` at `dc4a137`) |
| [`runs.jsonl`](runs.jsonl), [`result.json`](result.json) | one line per run; the registered statistic and each prediction |
| [`runs/`](runs/) | per run: `repeat.json` (settings, preflight, tenancy), the raw Nsight Compute export (`*.raw.csv`), its log, the neighbours' logs; reports on the Thor (SHA-256 in `ncu-rep.sha256`) |
| [`gpu-processes.csv`](gpu-processes.csv) | GPU processes every 2 s, 05:05-05:22 |

## Rebuild

```bash
uv run python -m visualizer.lab result lab/fa-l2-timeslice.toml   # reads /data/projects/rohan/lab/fa-l2-timeslice
```
