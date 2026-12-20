# Input period and deadline (#43, #17 "Input period and deadline miss rate", #16)

**Question:** For tenant 0 alone on the Thor GPU (20 SMs), how does the miss rate change with the
input period T, at D = T and at a fixed D, and does an independent repeat give the same counts?

**Answer.** In plain words: a frame takes about 1.51 s with the default clock governor, so the
model keeps up at T = 2 s and 5 s and misses every frame at T = 1 s (overwritten or late) and at
T = 1.5 s (late by a few milliseconds). The two independent repeats give the same D = T counts in
every cell. At a fixed D = 1.5 s, frames miss even when the GPU idles between them, and more at
T = 5 s than at T = 2 s: the longer the GPU idles, the lower the clock when the next frame
arrives (315 MHz at send for T = 5 s), and the longer the frame takes.

Misses / scheduled frames (late + unanswered), from [`period.txt`](period.txt):

| T (s) | D = T, rep 1 / rep 2 | fixed D = 1.5 s | fixed D = 2.0 s |
|---|---|---|---|
| 1.0 | 40/40 (27 late + 13 unanswered) / 40/40 (27 + 13) | 40/40 / 40/40 | 26/40 / 26/40 |
| 1.5 | 40/40 (all late) / 40/40 | 40/40 / 40/40 | 11/40 / 5/40 |
| 2.0 | 0/40 / 0/40 | 33/40 / 35/40 | 0/40 / 0/40 |
| 5.0 | 0/30 / 0/30 | 28/30 / 27/30 | 0/30 / 0/30 |

Service time (send to answer) and the GPU clock at send, medians per cell, from the frame history
in [`page/period.json`](page/period.json):

| T (s) | service (ms), rep 1 / rep 2 | GPU clock at send (MHz) | idle before dispatch (ms) |
|---|---|---:|---:|
| 1.0 | 1,512 / 1,513 | 1,386 | 1 |
| 1.5 | 1,516 / 1,511 | 1,386 | 1 |
| 2.0 | 1,521 / 1,523 | 1,242 | 477–479 |
| 5.0 | 1,556 / 1,553 | 315 | 3,443–3,447 |

With clocks pinned (`jetson_clocks`), the same frame took 1,420.7 ms
([E5 baseline](../2026-12-19-memory-e5-e6-overhead/README.md)): the default governor costs about
90 ms per frame even back to back, and about 40 ms more after 3.4 s of idle time.

**Check (#43 Frame history):** for every frame of all 8 cells, the page's wait, service and
lateness (computed from the raw timestamps) agree with the harness's own record logic
(`RequestRecord.waiting_s`, `report.service_time_s`, `RequestRecord.missed`), and the D = T miss
counts match the harness's (40 vs 40, ..., 0 vs 0): "history verified" in every row.

## How it was measured

- Config [`frameglass_period_20sm_shared.toml`](frameglass_period_20sm_shared.toml): the repo's
  [`configs/frameglass_period_20sm.toml`](../../configs/frameglass_period_20sm.toml) with the GPU-load
  limit at 100% (the GPU was shared that night; each record lists co-tenant GPU processes at
  send: none in any of these cells). Harness controller, one cell per T (40 frames, 30 at
  T = 5 s), one Sentinel-2 tile per frame (00000, 00001, ...), D = T recorded and fixed D applied
  to the same records.
- Repeat 1 07:55–08:03, repeat 2 08:03–08:11 (2026-12-19), each a fresh server per cell.
- Default clock governor (not pinned): whether idle time changes the frame is part of the question.
- Time origin: the frame's arrival (the feeder's schedule).

## Files

| file | what |
|---|---|
| [`cells/rep1/`, `cells/rep2/`](cells/) | each cell's `manifest.json`, `records.jsonl`, `power.csv`, `gpu_util.csv`, `preflight.csv` (raw) |
| [`page/index.html`](page/index.html) | the Frameglass page (charts, counts, frame history), opens offline |
| [`page/period.json`](page/period.json), [`period.txt`](period.txt) | every number on the page; the command's output |

## Rebuild

```bash
R=results/2026-12-19-input-period
uv run python -m visualizer.period $R/cells/rep1 $R/cells/rep2 --out $R/page --fixed-d 1.5 2.0 > $R/period.txt
```
