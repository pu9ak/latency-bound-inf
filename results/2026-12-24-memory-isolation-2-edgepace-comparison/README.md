# Do we see the camera misses that EdgePace reports next to an LLM?

**No.** EdgePace's numbers imply that about 9% of camera periods are missed on a Thor. We measured 0.7% next to the LLM and 1.4% without it. The match we had set beforehand was 5 to 19%, with under 0.5% for the cameras alone; both failed.

This is step 2 (G2) of the [memory-isolation protocol](../../control-folder/plans/memory-isolation-motivation.md). As in [EdgePace](https://arxiv.org/abs/2610.37307): 30 streams at 30 Hz decoded on the CPU, Llama-3.1-8B every 1.6 s, no GPU partition. Five pairs of 60 s runs, random order, clocks pinned.

| Run | Missed, cameras alone | Missed, next to the LLM | p99 alone | p99 next to the LLM |
|---|---|---|---|---|
| 1 | 0.28% | 1.62% | 28.6 ms | 34.6 ms |
| 2 | 0.51% | 0.11% | 27.9 ms | 25.2 ms |
| 3 | 6.14% | 0.00% | 39.4 ms | 24.9 ms |
| 4 | 0.00% | 1.17% | 23.0 ms | 33.6 ms |
| 5 | 0.00% | 0.45% | 23.0 ms | 26.7 ms |

**The slowdown is there, without the misses:** a frame takes 3% more CPU time next to the LLM in every pair (5.64 to 5.81 ms, 95% interval of the difference 0.16 to 0.19 ms), and 10% more while the LLM is answering. In the runs without bursts (below), p99 rises from 23.0 to about 25 ms.

## Caveats

- **Other programs caused nearly all the misses.** They come in bursts of a few seconds, with and without the LLM, when the load on the cameras' cores jumps from about 53% to as much as 99%. We do not know whose programs these were. `tegrastats.log.gz` has the load of every core. The split into runs with and without bursts was made after seeing the data.
- EdgePace does not publish its decoder, cores, clocks or code, so this does not show that its result is wrong. If its LLM and cameras shared CPU cores, that alone could cause misses.
- The video is our own clip with small keyframes ([why that matters](../2026-12-24-camera-design-sensitivity/)).

## Rebuild

```bash
uv run python -m harness.isolation table results/2026-12-24-memory-isolation-2-edgepace-comparison/raw
```

## Files

`raw/` holds one folder per run, copied unchanged from the Thor: `records.jsonl` (one row per model call), `cameras.csv.gz` (one row per stream and frame), `dram.csv.gz` (memory traffic), `tegrastats.log.gz` (load of every CPU core), `manifest.json` (all settings). The name is `<cell>@<repeat>-<time>`; the cells are defined in `configs/memory_isolation.toml`.
