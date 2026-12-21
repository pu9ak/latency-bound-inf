# Input period and deadline with two busy neighbours (#43, #17 "Input period and deadline miss rate")

**Question:** When tenant 0 shares the Thor GPU (20 SMs, time-slicing) with two neighbours that
keep it busy, how does its miss rate change with the input period T, at D = T and at a fixed D,
and does an independent repeat give the same counts?

**Answer.** In plain words: with two busy neighbours a frame takes about 4.5 s instead of
about 1.5 s alone ([alone runs](../2026-12-19-input-period/README.md)), about three times as
long, because the GPU takes turns between three programs. At D = T no frame misses from
T = 5 s up, in both repeats. A fixed D = 4.5 s sits right at the typical frame time, so 9 to 15
of 15 frames miss and the count moves between repeats. D = 6 s gives no misses anywhere.
Unlike the alone runs, a longer period does not slow the next frame: the neighbours keep the GPU
busy, so the clock is at its 1,386 MHz maximum at every send, and the frame time stays at
4.5–4.6 s from T = 5 s to T = 14 s.

Misses / scheduled frames (late + unanswered; no frame went unanswered), from
[`period.txt`](period.txt):

| T (s) | D = T, rep 1 / rep 2 | fixed D = 4.5 s, rep 1 / rep 2 | fixed D = 6.0 s, rep 1 / rep 2 |
|---|---|---|---|
| 5 | 0/15 / 0/15 | 12/15 / 11/15 | 0/15 / 0/15 |
| 7 | 0/15 / 0/15 | 9/15 / 14/15 | 0/15 / 0/15 |
| 10 | 0/15 / 0/15 | 12/15 / 11/15 | 0/15 / 0/15 |
| 14 | 0/15 / 0/15 | 12/15 / 15/15 | 0/15 / 0/15 |

Tenant 0's service time (send to answer) and GPU clock at send, per cell, from the frame history
in [`page/period.json`](page/period.json):

| T (s) | service median (min–max) ms, rep 1 | rep 2 | GPU clock at send (MHz), all frames |
|---|---|---|---:|
| 5 | 4,561 (4,364–4,852) | 4,554 (4,372–4,858) | 1,386 |
| 7 | 4,509 (4,452–4,861) | 4,552 (4,491–4,861) | 1,386 |
| 10 | 4,576 (4,484–4,874) | 4,562 (4,424–4,873) | 1,386 |
| 14 | 4,546 (4,471–4,842) | 4,540 (4,501–4,848) | 1,386 |

Wait (arrival to send) was at most 0.2 ms: tenant 0 never had a frame queued behind its own
previous frame.

**Were the neighbours really busy?** ([`command-output/neighbours.txt`](command-output/neighbours.txt))
For every tenant-0 frame in all 8 cells, each neighbour had a request in flight for at least
99.9% of the frame's send-to-answer interval (median 100.0%), with 0 errors in 27–72 neighbour
requests per cell. A neighbour request took a median 4.27 s at T = 5 s and 3.09 s at T = 14 s:
the neighbours slow down when tenant 0 sends more often. Every tenant-0 record lists exactly two
co-tenant GPU processes at send, the two neighbour `llama-server` processes.

**Check (#43 Frame history):** for every frame of all 8 cells, the page's wait, service and
lateness (computed from the raw timestamps) agree with the harness's own record logic, and the
D = T miss counts match the harness's (0 vs 0 in every cell): "history verified" in every row.

## How it was measured

- Config [`configs/frameglass_period_20sm.toml`](../../configs/frameglass_period_20sm.toml),
  cells `period-n3-T5`, `-T7`, `-T10`, `-T14` (sha256 `a4870a9962d4…` in every manifest):
  3 tenants, each a `llama-server` (Gemma 3 4B, QAT Q4_0) in its own container
  (`lbi-llama-server:v1`), time-slicing (no MPS), 20 SMs (GPU power-gating mask 512).
  Tenant 0 gets one Sentinel-2 tile per frame from the feeder, 15 frames after 5 warm-up frames,
  D = T from the frame's arrival (the feeder's schedule). The two neighbours send requests back
  to back ("saturating").
- Default clock governor: the GPU finisher restored the default clock limits (GPU 315–1,386,
  memory 665–4,266 MHz) before each repeat (22:46:27 and 00:42:36, `q43-resume.log`). The
  preflight saw 0% GPU load before every cell.
- Repeat 1: 22:46–22:59 EST on 2026-12-19. Repeat 2: 00:42–00:55 EST on 2026-12-20. Each cell
  starts fresh servers.
- The cells record harness commits `f5075b9`, `f63070a` and `4dbf0b5`. `harness/` and the
  config are the same in all three (`git diff f5075b9 4dbf0b5 -- harness configs/frameglass_period_20sm.toml`
  is empty).
- Between the repeats, Codex used the GPU (23:00–00:26, `GPU_COORDINATION.md`); repeat 2 started
  after Codex's processes were gone and the clocks were back at the defaults.

## Not tested

- Fixed D between 4.5 s and 6 s. The miss count at 4.5 s depends on where the deadline falls in
  the spread of frame times (4.36–4.87 s), so two repeats differ by up to 5 frames.
- MPS partitions and other neighbour loads: only time-slicing with two saturating neighbours.

## Files

| file | what |
|---|---|
| [`cells/rep1/`, `cells/rep2/`](cells/) | each cell's `manifest.json`, `records.jsonl`, `power.csv`, `gpu_util.csv`, `preflight.csv` and the neighbours' `background-*.jsonl` (raw) |
| [`page/index.html`](page/index.html) | the Frameglass page (charts, counts, frame history), opens offline |
| [`page/period.json`](page/period.json), [`period.txt`](period.txt) | every number on the page; the command's output |
| [`command-output/neighbours.txt`](command-output/neighbours.txt) | neighbour activity during tenant 0's frames |

## Rebuild

```bash
R=results/2026-12-19-input-period-neighbours
uv run python -m visualizer.period $R/cells/rep* --out $R/page --fixed-d 4.5 6.0 > $R/period.txt
uv run python visualizer/scripts/neighbours_check.py $R/cells/rep*/period-n3-*/ > $R/command-output/neighbours.txt
# a new repeat (GPU):
uv run python -m harness.controller configs/frameglass_period_20sm.toml \
    --cells period-n3-T5 period-n3-T7 period-n3-T10 period-n3-T14 --runs-dir <dir>
```
