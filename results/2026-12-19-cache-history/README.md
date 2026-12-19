# Cache history: consumer time after a producer touched N bytes (#19 buffer footprint, #17 cache history)

**Question:** A consumer reads an 8 MiB buffer A that was in L2. In between, a producer reads N bytes,
either of A itself ("same") or of an equal-pattern buffer B ("alternate"). At which footprint does
the consumer's time change, and does it matter whose buffer the producer touched?

**Answer.** In plain words: the L2 keeps A as long as A plus what the producer read fits in about
32 MiB. With the alternate buffer, the consumer stays fast (12.4 µs) through N = 24 MiB and is 3.2
times slower (39.4 µs) from N = 28 MiB: 8 + 24 = 32 MiB fits, 8 + 28 = 36 MiB does not. With the
same buffer, the consumer stays fast through N = 32 MiB and slows at N = 48 MiB (31.4 µs). The
predicted change point for the alternate buffer (N = 16 to 24 MiB) was too low by one step:
the L2 holds slightly more than predicted.

Medians of 20 trials, consumer read of 8 MiB, from [`command-output/summary.txt`](command-output/summary.txt):

| N (MiB) | 0 | 16 | 24 | 28 | 32 | 48 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| alternate (µs) | 12.45 | 12.45 | 12.62 | **39.42** | 39.39 | 39.54 | 39.55 |
| same (µs) | 12.16 | 12.32 | 12.35 | 12.40 | 12.40 | **31.39** | 31.66 |

Lines 2–14 (alternate) and 15–27 (same) of the summary give every N with its minimum and maximum.

## Prediction against result

The prediction was committed before the first run, in
[`cache_history.py` at `7b22cd5`](https://github.com/pu9ak/latency-bound-inf/blob/7b22cd5/visualizer/scripts/cache_history.py#L10-L19).

| Prediction | Result |
|---|---|
| alternate: change between N = 16 and 24 MiB, DRAM level by N = 32 MiB | Change between N = 24 and 28 MiB (12.62 → 39.42 µs); level reached at 28 MiB. **Partly wrong**: one step later than predicted. |
| same: flat at the L2-hit level for every N | Flat through N = 32 MiB, then 31.39 µs at N = 48 MiB. **Wrong for N ≥ 48 MiB**: a design slip. For N > 8 MiB the "same" producer also reads parts of A beyond the consumer's 8 MiB, so at large N it evicts the consumer's data too. |
| levels: ~5.9 µs from L2, ~33 µs from DRAM, plus a constant launch overhead | 12.4 µs and 39.4 µs: a constant of about 6.5 µs on both, so the measured difference (27 µs) is close to the predicted one (27 µs). |

The "same" series levels off at 31.4 µs, not 39.4 µs. Part of A still hits after the producer's
read. The data do not show which part.

## How it was measured

- `visualizer/scripts/cache_history.{cu,py}` at `4d4f0a7` (source SHA-256 in [`meta.json`](meta.json)).
- One trial: read a 256 MiB buffer to flush L2; consumer reads A (8 MiB, A now in L2); producer
  reads the first N bytes of A or of B; timed consumer read of A (CUDA events; `clock64` too).
  Kernel, grid (8 blocks per SM, 256 threads), buffer sizes and order are fixed; only N and the
  target change. 2 × 13 conditions × 20 repeats, in a shuffled order (fixed seed), after one
  warm-up round.
- Tenant: alone on the whole GPU (20 SMs), no MPS. Clocks pinned with `jetson_clocks` (GPU
  1,386 MHz, memory 4,266 MHz); all 520 trials record 1,386 MHz before and after. Preflight
  peak 0%; no other process on the GPU (queue log). Restored afterwards (default limits checked).
- The address trace that #19 asks for is not needed here: the kernels read exactly the bytes their
  arguments name.

## Files

| file | what |
|---|---|
| [`cache_history.csv`](cache_history.csv) | one row per trial (raw): rep, target, N, consumer bytes, ns, cycles, clock before and after |
| [`meta.json`](meta.json) | prediction, sizes, device, clocks, preflight, commit, source hash |
| [`command-output/summary.txt`](command-output/summary.txt) | median, min and max per target and N |

## Caveats

- One session of 20 repeats per condition. The medians are steady, but some single trials are slow
  (maxima up to 59 µs); medians are used.
- Steps of 4 MiB between 24 and 32 MiB: the change point is located to within that step.
- No L2 counter run (Nsight Compute on this program is not set up). The L2 explanation rests on
  the time levels matching the Step 1 L2 and DRAM figures.

## Rebuild

```bash
R=results/2026-12-19-cache-history
uv run python visualizer/scripts/cache_history.py --summary $R/cache_history.csv > $R/command-output/summary.txt
# run again (quiet GPU, clocks pinned): uv run python visualizer/scripts/cache_history.py --out DIR --reps 20
```
