# How low can we cap each side's memory traffic before it misses its own deadline?

**Cameras: 40 GB/s. LLM on 8 SMs: 90 GB/s.** These are the lowest levels we tried at which each side, alone, still meets its deadline. The pilot and the main experiment use them.

This is the caps step of the [memory-isolation protocol](../../control-folder/plans/memory-isolation-motivation.md). Each level ran once, alone: 30 s for the cameras, 40 s for the LLM. The rule was fixed beforehand: cameras under 0.5% of periods missed, LLM p99 under 1,600 ms.

| Cameras capped at | Periods missed | p99 (deadline 33.3 ms) |
|---|---|---|
| 20 GB/s | 99.9% | 58.7 ms |
| 30 GB/s | 96.8% | 49.1 ms |
| **40 GB/s** | **0.35%** | 30.7 ms |
| 60 GB/s | 0.93% | 32.1 ms |

| LLM capped at | Answers late | p50 / p99 (deadline 1,600 ms) |
|---|---|---|
| 60 GB/s | 100% | 1,796 / 1,892 ms |
| **90 GB/s** | **0%** | 1,234 / 1,237 ms |
| 120 GB/s | 0% | 1,079 / 1,084 ms (never pauses) |

## Caveats

- **The caps themselves cost time.** Alone and uncapped, a camera period takes 8.6 ms, and 24.5 ms at 40 GB/s, although the cameras average only 17 GB/s: they work in bursts. The LLM slows from 1,079 to 1,234 ms at 90 GB/s.
- The 60 GB/s camera run missed more than the 40 GB/s one. Memory traffic briefly reached 130 GB/s, which the capped cameras cannot cause, so another program probably disturbed it.
- The first LLM runs used a cap that averaged over a whole answer. It let the LLM save up allowance while reading the prompt, so 90 and 120 GB/s never slowed it. We corrected it and repeated the runs. The old ones are not here; they stay on the Thor in `caps-llm-averaged`.

## Files

`raw/` holds one folder per run, copied unchanged from the Thor: `records.jsonl` (one row per model call), `cameras.csv.gz` (one row per stream and frame), `dram.csv.gz` (memory traffic), `tegrastats.log.gz` (load of every CPU core), `manifest.json` (all settings).

## Rebuild

```bash
uv run python -m harness.isolation table results/2026-12-24-memory-isolation-3-traffic-caps/raw
```
