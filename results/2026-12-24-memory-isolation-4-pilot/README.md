# Does the full experiment run without faults?

**Yes, but the Thor was too busy for the numbers to count.** Every arm ran without errors. Only 3 of the 15 usable runs were undisturbed, so read nothing about slowdown from this folder; the main experiment repeats every arm ten times.

This is the pilot (step g3) of the [memory-isolation protocol](../../control-folder/plans/memory-isolation-motivation.md): two rounds of all arms, 60 s each, with an LLM (Llama-3.1-8B) and 14 colour camera streams.

| Arm | Round | Cameras p50 / p99 (deadline 33.3 ms) | Periods missed | LLM p50 / p99 (deadline 1,600 ms) | Undisturbed |
|---|---|---|---|---|---|
| A1 cameras alone | 1 | 8.6 / 9.4 ms | 0% | | |
| | 2 | 8.6 / 16.7 ms | 0.06% | | |
| A2 LLM alone, 8 SMs | 1 | | | 1,078 / 1,090 ms | yes |
| | 2 | | | 1,082 / 1,167 ms | |
| A3 both, 8 SMs | 1 | 8.7 / 9.2 ms | 0% | 1,103 / 1,164 ms | yes |
| | 2 | 8.9 / 13.0 ms | 0% | 1,113 / 1,210 ms | |
| A4 LLM + CPU arithmetic | 1 | | | 1,087 / 1,153 ms | |
| | 2 | | | 1,152 / 1,276 ms | |
| A5 cameras + GPU arithmetic | 1 | 8.6 / 11.2 ms | 0% | | |
| | 2 | 8.6 / 13.1 ms | 0% | | |
| A6 both, traffic capped | 1 | 26.3 / 32.1 ms | 0.72% | 1,243 / 1,284 ms | |
| | 2 | 25.9 / 37.0 ms | 3.42% | 1,275 / 1,375 ms | |
| A2 LLM alone, 20 SMs | 1 | | | 512 / 530 ms | yes |
| | 2 | | | 513 / 528 ms | |
| A3 both, 20 SMs | 1 | 8.6 / 12.7 ms | 0% | 546 / 625 ms | |
| | 2 | no usable run: someone else used the GPU in all three attempts | | | |

No LLM answer was late in any run.

## Who disturbed it, and how we can tell

The other programs on the CPU were a labmate's builds and shell scripts, and our own editor and Claude session, which was also analysing data during some runs. A run counts as disturbed if any of these holds:

| Check | Limit | When we set it |
|---|---|---|
| Other programs' share of the measured CPU cores | over 2% on average, or over 10% in any one second | before the pilot |
| Time the cameras' threads waited for a core | over 0.1% | after the pilot, before the main run |
| Seconds with CPU memory traffic over 10 GB/s above the run's quiet level | over 2% of them | after the pilot, before the main run |

We added the last two because the first missed real disturbance. Programs that live under a second went unseen. And in round 2 of A2, where none of our CPU work runs, the CPU moved up to 35 GB in one second while hardly any processor time was used. A labmate's `sed` ran in each of the three busiest seconds, so it is the likely cause, not a proven one.

Runs with someone else's program on the GPU are not usable at all, and are repeated.

## Caveats

- Two of the three limits were chosen after seeing these runs. That is another reason not to quote numbers from here.
- The first attempt at the pilot (12:23) gave no usable run, because a labmate's job held the GPU throughout. Its 15 empty runs are not copied here; they stay on the Thor.

## Files

`raw/` holds one folder per run that produced data, usable or not, copied from the Thor: `records.jsonl` (one row per model call), `cameras.csv.gz` (one row per stream and frame), `dram.csv.gz` (memory traffic), `interference.csv.gz` (every program that used the CPU, second by second), `tegrastats.log.gz` (load of every CPU core), `manifest.json` (all settings). The only change: other people's names in program paths became `labmate`.

## Rebuild

```bash
uv run python -m harness.isolation table results/2026-12-24-memory-isolation-4-pilot/raw
uv run python -m harness.isolation interference results/2026-12-24-memory-isolation-4-pilot/raw
```
