# Do an LLM and cameras slow each other down through memory?

**Yes, by a few percent, and nobody misses a deadline.** Next to the LLM, the cameras' p99 rises 5% (LLM on 8 SMs) or 17% (LLM on all 20 SMs). Next to the cameras, the LLM's typical answer takes 2% (8 SMs) or 5% (20 SMs) longer. Neighbours that keep the CPU or GPU just as busy with arithmetic, and almost no memory traffic, cause little or none of the typical slowdown. Capping memory traffic in software costs far more time than it saves.

This is the main run of the [memory-isolation protocol](../../control-folder/plans/memory-isolation-motivation.md): Llama-3.1-8B and 14 colour camera streams, all arms, 10 rounds in random order, 60 s per run, 2026-12-24 and 25.

## Results

Medians over rounds. The change is the median of the per-round differences, with a 95% bootstrap interval, from undisturbed pairs only.

| Cameras (deadline 33.3 ms) | p50 | p99 | p99 change | Undisturbed pairs |
|---|---|---|---|---|
| Alone | 8.6 ms | 8.7 ms | | |
| Next to the LLM on 8 SMs | 8.7 ms | 9.2 ms | +4.6% [+3.8, +5.8] | 5 |
| Next to the LLM on 20 SMs | 8.6 ms | 10.2 ms | +17% | 2 |
| Next to GPU arithmetic on 8 SMs | 8.6 ms | 8.8 ms | +0.3% [-0.3, +1.3] | 5 |
| Next to the LLM on 8 SMs, both capped | 25.2 ms | 26.3 ms | +201% | 2 |

| LLM (deadline 1,600 ms) | p50 | p50 change | p99 | p99 change | Undisturbed pairs |
|---|---|---|---|---|---|
| 8 SMs, alone | 1,079 ms | | 1,085 ms | | |
| 8 SMs, next to the cameras | 1,102 ms | +2.2% [+2.1, +2.3] | 1,122 ms | +3.4% [+2.7, +3.8] | 7 |
| 8 SMs, next to CPU arithmetic | 1,083 ms | +0.3% [+0.3, +0.5] | 1,104 ms | +1.3% [+1.2, +2.1] | 6 |
| 8 SMs, next to the cameras, both capped | 1,241 ms | +15% | 1,256 ms | +16% | 2 |
| 20 SMs, alone | 511 ms | | 526 ms | | |
| 20 SMs, next to the cameras | 538 ms | +5.2% | 571 ms | +8.6% | 2 |

Over all ten rounds, disturbed ones included, the typical changes are the same: LLM +2.2% (8 SMs) and +5.5% (20 SMs).

**Misses.** The LLM was never late. The cameras missed at most 0.11% of periods in any uncapped run, alone or not, and 0.06 to 2.9% with the caps. By the rules we fixed beforehand, all four claims about misses fail: neither side makes the other miss, and the caps help neither.

## Programs outside the experiment

37 of the 80 runs were disturbed, most of them in the first four rounds, when other people's short-lived programs kept up to about one CPU core busy. We kept them, because they show something themselves. `outside_load.py` compares each LLM answer and camera period, in the runs where that side is alone, with the outside CPU memory traffic at that moment:

| Outside CPU memory traffic | Low | High |
|---|---|---|
| LLM generating, 8 SMs | 693 ms | 746 ms (7 answers) |
| LLM generating, 20 SMs | 342 ms | 384 ms (2 answers) |
| Camera period, p50 / p99 | 8.6 / 8.7 ms | 13.0 / 26.0 ms (90 periods) |

Low is under 1 GB/s for the LLM and under 2 GB/s for the cameras; high is 20 to 40 GB/s for the LLM and over 80 GB/s for the cameras. The cameras mostly lost their cores: their computing time grew only 5%. Pinning a program to cores does not reserve them. This part was an accident, not a controlled test.

## Caveats

- **There is no GPU-arithmetic control at 20 SMs.** The 17% fits memory contention, but this run cannot rule out another effect of the bigger GPU share.
- **The LLM's p99 is close to its slowest answer,** because each run has only 38 answers. About a third of its p99 rise on 8 SMs also appears next to CPU arithmetic, so it is not all memory.
- Rows with two undisturbed pairs have no interval. The same changes appear in the other late rounds, which were only slightly over a disturbance limit.
- Two of the disturbance limits were set after the pilot, before we looked at any main-run data.

## Files

`raw/` holds the usable run of every arm and round, copied from the Thor; labmates' names in program paths became `labmate`. Runs that someone else's GPU program spoiled were repeated and stay on the Thor. Columns are as in the [pilot](../2026-12-24-memory-isolation-4-pilot/README.md#files). `outside_load.py` reads the pilot and main runs on the Thor, not this folder.

## Rebuild

```bash
uv run python results/2026-12-24-memory-isolation-5-main-experiment/paired.py results/2026-12-24-memory-isolation-5-main-experiment/raw
uv run python -m harness.isolation verdict results/2026-12-24-memory-isolation-5-main-experiment/raw
uv run python -m harness.isolation interference results/2026-12-24-memory-isolation-5-main-experiment/raw
```
