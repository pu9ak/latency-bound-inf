# Cache history: consumer time after a producer touched N bytes (#19 buffer footprint, #17 cache history)

**Question:** A consumer reads an 8 MiB buffer A that was in L2. In between, a producer reads N bytes,
either of A itself ("same") or of an equal-pattern buffer B ("alternate"). At which footprint does
the consumer's time change, and does it matter whose buffer the producer touched?

**Answer.** In plain words: the L2 keeps A as long as A plus what the producer read fits in about
32 MiB. With the alternate buffer, the consumer stays fast (12.4 µs) through N = 24 MiB and is 3.2
times slower (39.4 µs) from N = 28 MiB: 8 + 24 = 32 MiB fits, 8 + 28 = 36 MiB does not. With the
same buffer, the consumer stays fast through N = 32 MiB and slows at N = 48 MiB (31.4 µs). The
predicted change point for the alternate buffer (N = 16 to 24 MiB) was too low by one step:
the L2 holds slightly more than predicted. **The L2 counters (Nsight Compute, added 2026-12-20)
confirm this:** the consumer's L2 hit rate falls from 95% to under 0.2% exactly where its time
jumps, and in the "same" series about 24% of its reads still hit at N = 48 MiB, which is why
that series levels off below the full DRAM time.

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
| [`ncu/`](ncu/) | the two Nsight Compute runs: `meta.json` (command, clocks, commit), `raw.csv` (every profiled launch), `ncu.log`; reports on the Thor, checksums in `ncu-rep.sha256` |
| [`command-output/ncu-l2-5reps.txt`](command-output/ncu-l2-5reps.txt), [`ncu-l2-1rep.txt`](command-output/ncu-l2-1rep.txt) | L2 counters per target and N |

## L2 counters (Nsight Compute, 2026-12-20)

The timed consumer read under Nsight Compute: application replay without cache flushes (each
pass reruns the whole deterministic program, so the L2 holds what the trial left there), clock
control off, only kernels inside the NVTX ranges `timed <target> <N>` profiled. 5 repeats of the
12 conditions in one process, from
[`command-output/ncu-l2-5reps.txt`](command-output/ncu-l2-5reps.txt) (medians; the consumer reads
8 MiB, about 263,000 L2 sectors, in every condition):

| N (MiB) | 0 | 16 | 24 | 28 | 32 | 48 |
|---|---:|---:|---:|---:|---:|---:|
| alternate, L2 hit % | 99.80 | 99.81 | 94.85 | **0.13** | 0.14 | 0.19 |
| same, L2 hit % | 99.72 | 99.71 | 99.76 | 99.75 | 94.96 | **23.81** |
| alternate, L2 miss sectors | 637 | 632 | 13,300 | 262,858 | 262,863 | 262,878 |
| same, L2 miss sectors | 644 | 646 | 657 | 611 | 12,945 | 200,348 |

- **Alternate:** the hit rate falls between N = 24 and 28 MiB, the same step where the time
  jumps from 12.6 to 39.4 µs. At N = 24 MiB about 5% of A's sectors already miss, which the
  time does not show (12.62 against 12.45 µs).
- **Same:** the hit rate stays above 99% through N = 28 MiB, is 95% at 32 MiB and 24% at
  48 MiB. So at N = 48 MiB the producer evicted about three quarters of A, not all of it: this
  answers why that series levels off at 31.4 µs, not 39.4 µs.
- Repeats agree within 0.5 points, except one launch: the first profiled launch of the process
  saw a cold L2 in all three processes run (the 1-repeat run below, the 5-repeat run, and a
  4-launch filter test), whatever its condition. In the 5-repeat run that launch is the 0.13%
  minimum of "same, N = 48 MiB"; the medians do not use it.
- A 1-repeat run ([`command-output/ncu-l2-1rep.txt`](command-output/ncu-l2-1rep.txt)) gives the
  same values, apart from its own first launch ("alternate, N = 0": 0.14%).
- Kernel times under Nsight Compute are not comparable with the timing runs: the clocks were at
  the default governor (315 MHz at the start), not pinned, and profiling adds its own time. Only
  the counters are used here. DRAM bytes (`dram__bytes_read.sum`) are not in the Thor export.
- Build: `cache_history-41aeee16bbd9` (source SHA-256 `41aeee16…`, commit `4d213ec`). It differs
  from the timed build (`b5df71af…`, `7b22cd5`) only in the NVTX marking: with
  `CACHE_HISTORY_MARK=1` it wraps each timed read in a range and synchronises after it.
- Run 2026-12-20 01:45 EST, alone on the GPU (20 SMs), no other process on it (coordination file).
  The capture recorded harness commit `6fd77b0-dirty`: the uncommitted change was the fix that
  lets the root capture find the benchmark build in the invoking user's home, committed with this
  write-up. An earlier attempt at 01:43 profiled no kernels (NVTX filter `timed/` matches only a
  range named exactly "timed"); the filter is now `regex:^timed/`.

## Caveats

- One session of 20 repeats per condition. The medians are steady, but some single trials are slow
  (maxima up to 59 µs); medians are used.
- Steps of 4 MiB between 24 and 32 MiB: the change point is located to within that step.
- The L2 counter run has 5 repeats per condition, in one process, at default clocks.

## Rebuild

```bash
R=results/2026-12-19-cache-history
uv run python visualizer/scripts/cache_history.py --summary $R/cache_history.csv > $R/command-output/summary.txt
uv run python visualizer/scripts/cache_history_ncu.py $R/ncu/20261220-014522-ncu-cache-history > $R/command-output/ncu-l2-5reps.txt
# L2 counters again (root; build in ~/.cache/lbi-cache-history, MiB = 1048576):
sudo .venv/bin/python -m visualizer.capture --name cache-history \
    --ncu-program ~/.cache/lbi-cache-history/cache_history-41aeee16bbd9 \
    --ncu-program-args "5 8388608 0 16777216 25165824 29360128 33554432 50331648" \
    --ncu-env CACHE_HISTORY_MARK=1 --ncu-nvtx-include "regex:^timed/"
# run again (quiet GPU, clocks pinned): uv run python visualizer/scripts/cache_history.py --out DIR --reps 20
```
