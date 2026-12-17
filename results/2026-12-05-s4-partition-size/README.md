# GPU partition size and frame time, rep1 on the 12-SM boot (#14, 2026-12-05)

**Question (#14):** How does one Gemma 3 4B tenant's frame time change with the number of SMs it
gets? At 6 SMs, do busy neighbours slow it? With three busy tenants, how does a 6-SM MPS
partition compare with time-slicing the whole GPU?

**Answer (rep1, one repeat, 60 frames per cell, D applied afterwards):**

- **SM count:** engine time scales almost as 1 / SMs, and slightly better than that at small partitions.
  From the full-device reference (2233.7 ms engine p50 on 12 SMs),
  1 / SMs gives 2680.4, 4467.4 and 6701.1 ms at 10, 6 and 4 SMs. Measured: 2635.1, 4296.0 and
  6371.9 ms. A 12-SM MPS partition is the same as no MPS (engine p50 2234.4 against 2233.7 ms).
- **Fit:** t(n) = a + b / n fits frame time (p50 per cell, five one-tenant cells, 4 to 12 SMs) with
  a = 295.3 ± 7.6 ms and b = 24862 ± 50 SM·ms (± one standard error). No residual is larger
  than 10.1 ms. Engine time: a = 159.5 ± 6.9 ms, b = 24840 ± 46 SM·ms. A research memo
  predicted a ≈ 320 ms and b ≈ 24600 SM·ms from 20- and 6-SM points on other boots.
- **Admission rule** n ≥ b / (D − a), on frame p50, MPS chunks of 2 SMs: D = 3 s needs 9.2 SMs
  (10), D = 4.5 s needs 5.9 (6), D = 6 s needs 4.4 (6). With a and b each raised by two standard
  errors the whole-chunk counts are the same. The rule uses the median: at D = 4.5 s, the 6-SM p99
  (4465.6 ms) is still inside 4.5 s, with little room.
- **Neighbours at 6 SMs:** no effect within the frame-to-frame spread. Frame p50 is 4437.7 ms alone on 6 SMs,
  4447.4 ms with idle neighbours on 4 and 2 SMs, and 4444.5 ms with busy neighbours.
- **Partition against time-slicing, three busy tenants:** the 6-SM partition answers in 4444.5 ms
  (p50), 2681.3 ms faster than time-slicing (7125.8 ms). The equal 4/4/4 split (6538.1 ms) is
  587.7 ms faster than time-slicing. At D = 7 s, time-slicing misses 47 of 60 frames; both
  partitions miss none. At D = 5 s, the 4/4/4 split and time-slicing miss 60 of 60; the 6-SM
  partition misses none. No frame went unanswered in any cell.
- **Difference from the pilot:** on 20 SMs the pilot measured about 4.4 s on 6 SMs and about 4.5 s for three
  busy time-sliced tenants. On this 12-SM boot the 6-SM partition is the same (4444.5 ms), but
  time-slicing is about 3x the full-device frame (7125.8 against 2373.2 ms). The 12-SM GPU has
  less to share, so the time-sliced tenant gets less of it than on 20 SMs.

All numbers above are copied from [`command-output/partition.txt`](command-output/partition.txt).
No predictions are filled in yet (`predictions.csv`, see below).

## Figures

- [`figures/sm_curve.png`](figures/sm_curve.png): frame time (a) and engine time (b) against verified
  SMs, one-tenant cells, with the 1 / SMs curve from the full-device reference. 20 SMs is unavailable on this boot.
- [`figures/sharing_misses.png`](figures/sharing_misses.png): share of frames that miss each D, for the
  three-tenant cells and the reference.
- [`figures/clocks.png`](figures/clocks.png): each frame's GPU clock at send and during service, and
  how long the clock took to climb after the send.
- [`figures/miss_vs_deadline.png`](figures/miss_vs_deadline.png): every cell, from `harness.compare`.

## Settings

- **Code:** cells ran from commit `fa4607f` (PR #30), copied to `~/lbi-s4-fa4607f` on the Thor without `.git`, so
  `harness_commit` is empty in the manifests (`command-output/device-state-start.txt` names the commit).
  The analysis is `harness/partition.py` on this branch.
- **Config:** [`s4_12sm.toml`](s4_12sm.toml), copied from `configs/` (sha256 in `cells.csv`).
- **Device:** boot 2026-11-30 16:39:19, power mode 120W, power-gating mask 17353, 12 SMs
  (`tenancy.gpu_sms` of every partitioned cell). Verified SMs per cell: MPS's `sms_verified`.
  The no-MPS cells take 12 from the partitioned cells with the same mask.
- **Clock:** not pinned (no sudo). In the one-tenant cells and the idle-neighbour cell the GPU idles at 315 MHz
  between frames: every frame is sent at 315 MHz (4-SM cell up to 396 MHz) and reaches 1386 MHz
  174 to 192 ms (p50) after the send. With busy neighbours the GPU stays at 1386 MHz, so frames
  are sent at 1386 MHz. Every frame ran at a median of 1386 MHz, memory 3200 MHz.
- **Tenant 0:** Gemma 3 4B QAT Q4_0, llama.cpp `bee2332` in container `lbi-llama-server:v1`, one-token
  answer, 301 prompt tokens. T = 10 s, 60 frames after 5 warm-up frames.
- **Time origin:** frame arrival in the mailbox (`t_arrival`). Frame time = arrival to answer.
  Engine time = llama-server's prompt + decode time.
- **Neighbours:** saturating neighbours (tenants 1 and 2) had a request running for the whole cell, with no errors
  (`requests.csv`, tenants 1 and 2).
- **Other GPU jobs:** the preflight passed before every cell (peak 2 to 5%, `preflight.csv`). The
  one-tenant cells are `clean` between frames (`command-output/compare.txt`). Total load cannot
  check the three-tenant cells.
- **Raw cells:** `/data/projects/rohan/runs/s4-12sm/rep1/` on the Thor (`raw_dir` in `cells.csv`). All of
  `power.csv` is in this folder (36 MB).

## Caveats

- One repeat. #14 needs an independent repeat of each cell, and the spread across repeats.
- The idle one-tenant frames start at the 315 MHz floor; the busy-neighbour frames do not. The
  6-SM cells do not show the difference (4437.7 ms alone, 4444.5 ms busy), but a pinned clock
  would remove the question.
- In the time-sliced row, "1/SM" uses the whole GPU (12 SMs). Time-slicing shares time, not SMs,
  so that column does not apply there.
- The trace check of #14 (kernel time, scheduling, memory traffic) needs separate profiling runs.
  None are in this folder. Profiling runs of #14 step 8 on the 20-SM boot (6-SM partition against
  time-slicing, three busy tenants), with capture links and a DRAM example, are in
  [`../2026-12-17-frameglass-gpu-sharing/`](../2026-12-17-frameglass-gpu-sharing/) (Frameglass, #17).

## Predictions

`predictions.csv` is the empty file for Pulak's predictions (#14 step 5), one row per verified SM count. Pulak fills it in.
Columns: `verified_sms, reference_run, statistic (p50, p99, mean, max, min), predicted_frame_ms,
predicted_engine_ms, reason, written_on (YYYY-MM-DD)`. Rep1 is the reference run, so it is not an
independent check. `harness.partition` marks every cell that ran before `written_on`.

## Reproduce

```bash
# copy the finished cells from the Thor (read only)
rsync -a jetson-thor:/data/projects/rohan/runs/s4-12sm/rep1/s4-* <scratch>/rep1/
uv run python -m harness.collect <scratch>/rep1/s4-* -o results/2026-12-05-s4-partition-size
uv run python -m harness.partition results/2026-12-05-s4-partition-size --deadline 5 --deadline 7 --deadline 10 \
    --admit 3 --admit 4.5 --admit 6
uv run python -m harness.compare results/2026-12-05-s4-partition-size
```

Add `--frames DIR` to `harness.partition` for one CSV per cell with each frame's times and clocks.
