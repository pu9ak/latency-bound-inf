# Do an LLM and 14 cameras slow each other down on the Thor?

**Yes, both slow down, but neither misses a deadline.** The cameras' p99 rises by 20% when the LLM has the whole GPU, and by 5% when it has 8 of the 20 SMs. The LLM's p99 rises by 3 to 6%.

This is step 1 (G1) of the [memory-isolation protocol](../../control-folder/plans/memory-isolation-motivation.md). The cameras run on the CPU (OpenCV, 14 real 1080p streams, 10 pinned cores), Llama-3.1-8B on the GPU. Clocks were pinned. Each cell ran twice for 40 s.

| p50 / p99 | Alone | Together | Deadline |
|---|---|---|---|
| Cameras, LLM on 20 SMs | 8.6 / 8.7 ms | 8.6 / 10.4 ms | 33.3 ms |
| Cameras, LLM on 8 SMs | 8.6 / 8.7 ms | 8.7 / 9.1 ms | 33.3 ms |
| LLM on 20 SMs | 510 / 535 ms | 536 / 566 ms | 1,600 ms |
| LLM on 8 SMs | 1,079 / 1,081 ms | 1,098 / 1,115 ms | 1,600 ms |

The cameras' median hides the effect, because the LLM is idle about two thirds of the time on 20 SMs. While it answers, a camera period takes 10.1 ms (median) instead of 8.6 ms.

**With the live hardware decoder** instead of pictures decoded beforehand, the LLM on 8 SMs slows by 14% (1,228 ms median), and a camera period takes 9.2 instead of 8.8 ms. The decoder uses the GPU, so this is probably GPU sharing. It is not proven.

**The robot policies alone** meet their deadlines: pi0.5 p99 133 ms (deadline 200), OpenVLA-OFT p99 262 ms on 14 SMs and 202 ms on 20 (deadline 400).

**How memory delay rises with traffic** (`raw/curves`):

| Who waits | Without traffic | Other side at full rate |
|---|---|---|
| CPU, GPU copying at 228 GB/s | 174 ns | 212 ns (+22%) |
| GPU, CPU copying at 200 GB/s | 541 ns | 841 ns (+55%) |

## Caveats

- **Not shown yet: that memory causes the slowdown.** The controls without memory traffic run in the main experiment.
- The LLM's p99 comes from 50 answers. Its two runs alone on 20 SMs gave 512 and 547 ms.
- Another user's process held GPU memory during the whole pi0.5 run, so the analysis skips that run. It answers pass or fail only.
- The queue reported two other GPU processes during the curves. They were ours or gone too soon to identify; the three repeats agree.

## Rebuild

```bash
uv run python -m harness.isolation table results/2026-12-24-memory-isolation-1-llm-next-to-cameras/raw
uv run python -m harness.isolation curves results/2026-12-24-memory-isolation-1-llm-next-to-cameras/raw/curves
```

The table gives values per run. The p99s above pool the runs of a cell.

## Files

`raw/` holds one folder per run, copied unchanged from the Thor: `records.jsonl` (one row per model call), `cameras.csv.gz` (one row per stream and frame), `dram.csv.gz` (memory traffic), `tegrastats.log.gz` (load of every CPU core), `manifest.json` (all settings). The name is `<cell>@<repeat>-<time>`; the cells are defined in `configs/memory_isolation.toml`.
