# Results

One folder per question, named `<YYYY-MM-DD>-<question>` so they sort by date.
Each folder holds raw measurements, never statistics: p50, p99, miss rates and energy
are computed from the tables when a figure or table is made, so any other statistic
can be computed later from the same data.

| Folder | Question | Answer so far | Status |
|---|---|---|---|
| [2026-11-04-gate1-dummy](2026-11-04-gate1-dummy/) | Does the harness keep time and count misses as the dummy model predicts? | Yes on the Thor (all four checks pass); macOS descheduling breaks (a) | done; raw cells lost, only checker output kept |
| [2026-11-04-gate2-real-model](2026-11-04-gate2-real-model/) | Does Gemma 3 4B answer keep/drop in one token, correctly, at steady latency? | One token and 96% agreement yes; latency spread failed because a labmate shared the GPU | done |
| [2026-11-19-space-multitenancy-initial](2026-11-19-space-multitenancy-initial/) | Do other VLM tenants on the GPU make tenant 0 miss its deadline? | Yes: two busy neighbours make every frame ~2.9x slower; equal MPS partitions isolate but are always slow | first look, 12 frames per cell |
| [2026-11-30-preflight-and-partition-checks](2026-11-30-preflight-and-partition-checks/) | Do the GPU-load preflight (#11) and MPS partition sizes (#13) work on the Thor? | Yes: busy GPU waited or skipped; MPS reported 10, 6 and 4 SMs as asked | checks, not results; 5 frames per cell |
| [2026-12-02-pr22-partition-checks](2026-12-02-pr22-partition-checks/) | At the PR #22 head, do the partition check's exit statuses, partition sizes and skipped manifests work on the Thor? | Yes on the 12-SM boot: exit 0, 3 and 1 as documented; MPS reported 6 SMs as asked; a too-big cell wrote a `does_not_fit` manifest | checks, not results; no frames |
| [2026-12-03-miss-causes](2026-12-03-miss-causes/) | Why did each missed frame in three saved cells miss (#5)? | In both partitioned cells every served miss is `slow_service`: the median frame is already over D = T. Neighbour bursts add about 1.5%; GPU load cannot separate tenants | first look, 5 to 27 frames per cell; `power.csv` kept on the Thor (checksums in the folder) |
| [2026-12-05-s4-partition-size](2026-12-05-s4-partition-size/) | How does frame time change with MPS partition size, and does a 6-SM partition beat time-slicing with three busy tenants (#14)? | Engine time scales about as 1/SMs on the 12-SM boot; busy neighbours do not slow a 6-SM partition; time-slicing is 2.7 s slower than the 6-SM partition (p50) | rep1 of S4, 60 frames per cell; predictions and repeats to come |
| [2026-12-05-s1-neighbour-load](2026-12-05-s1-neighbour-load/) | Do busy neighbours make tenant 0 miss D = 3 s, time-sliced or on [4, 4, 4] MPS partitions (#20, S1)? | Yes: alone 0 of 60 frames miss D = 3 s; with two saturating or bursty neighbours 60 of 60 miss, in both sharing modes; none miss D = T = 10 s | rep1, 60 frames per cell, 12-SM boot; the bursty neighbours were busy about 97–99% of the time, so light load is not tested |
| [2026-12-05-s2-period](2026-12-05-s2-period/) | Alone, which periods T can tenant 0 meet with D = T (#20, S2 / Gate 3)? | T = 20 and 5 s: 0 of 60 miss; T = 2 and 1.5 s: 60 of 60 miss. All four counts match the pre-registered prediction | rep1, 60 frames per cell, 12-SM boot |
| [2026-12-10-thor-checks-20sm](2026-12-10-thor-checks-20sm/) | Do container cells without `[tenancy]` (#35) and the engine/client split (#29) run on the Thor? | Yes: host and container cells each 20 of 20 ok, streamed and engine timings recorded, nothing left running | 20-SM boot, functional checks, 20 frames per cell |
| [2026-12-10-build-ab-20sm](2026-12-10-build-ab-20sm/) | How much does llama.cpp `9d7b2d7` (head-72 flash attention) speed up a frame, and does the 12-SM fit predict 20 SMs? | Frame p50 1534 → 788 ms (1.95x); the fit predicted 1538 ms for the old build; answers agree on 57 of 60 | 20-SM boot, 60 frames per cell, old build run twice; pre-registered |
| [2026-12-10-stack-b-smolvla-20sm](2026-12-10-stack-b-smolvla-20sm/) | Does Stack B run through the controller and repeat the old run_b1 SmolVLA latency (#6)? | Yes: p50 284.9 ms vs 289.2 ms (−1.5%) | 20-SM boot, 20 frames, one repeat |
| [2026-12-17-frameglass-gpu-sharing](2026-12-17-frameglass-gpu-sharing/) | With three busy tenants on 20 SMs, where does tenant 0's frame go on a 6-SM MPS partition vs. time-slicing, and does DRAM traffic differ (#17, #14 trace check)? | Same frame time within run-to-run variation; time-sliced, neighbours hold the GPU 2752 ms of a 4357 ms span and tenant 0's kernel intervals absorb it; `flash_attn_tile` reads 2.4% of peak DRAM alone on 6 SMs, ~10% with all 20 SMs or three tenants; a lone tenant's GPU clock starts each frame at 315 MHz | Frameglass demo: 2 pairs of nsys captures + 2 idle-neighbour captures (SoC DRAM metrics, as root), 4 frames each, static report |
| [2026-12-18-memory-first-look](2026-12-18-memory-first-look/) | What do the saved Frameglass captures say about memory (#19 E2, E3, E7, E8)? | A real frame uses at most 19% of the language model's 209.5 MiB GPU compute buffer, all of the vision encoder's (E7); host pin takes 3.1 ms with the GPU idle (E8); no repeatable switch-back slowdown (E3); DRAM traffic ~10% of peak in every kernel family (E2, not answered) | first look; E4 added 2026-12-19: busy neighbours slow small memory-heavy families 7–13%, frame +1.1% |
| [2026-12-19-thor-memory-speeds](2026-12-19-thor-memory-speeds/) | How fast are the Thor GPU's L1, L2 and DRAM (#19 Step 1)? | Latency 40 / 243 / 716–758 cycles (L1 / L2 / DRAM); read bandwidth ~1.4 TB/s from L2, 256 GB/s from DRAM (94% of 273) | clocks pinned (GPU 1386, memory 4266 MHz) and restored; 5 repeats; on 6 SMs L2 595 GB/s (42%), DRAM 195 GB/s (76%) |
| [2026-12-19-memory-ncu](2026-12-19-memory-ncu/) | Nsight Compute on tenant 0's top kernel groups: memory stalls, L2, expected time (#19 E1, E2, E4; checks) | `flash_attn_tile` 4% memory stalls, 46.6 ms vs 2.3 ms memory-only (E1); language model 19.0% vs encoder 8.5% time-weighted (E2); E4 L2 under busy MPS: not reproducible (±36 points); ncu bytes match kernel shapes within 0.1–0.6%; time-sliced with busy neighbours (#43 L2 comparison, 2 repeats, within ±0.3 points): hit rates equal the flushed-cache values, `flash_attn_tile` lower (91.0–91.5% vs 97%) | two rounds; ncu as root, one launch per group; under MPS with busy neighbours the rounds disagree (E4 L2 not measurable this way) |
| [2026-12-19-cache-history](2026-12-19-cache-history/) | After a producer reads N bytes, when does an 8 MiB consumer stop hitting L2 (#19 buffer footprint, #17 cache history)? | Another buffer: 12.4 µs through N = 24 MiB, 39.4 µs from 28 MiB (L2 keeps about 32 MiB); the same buffer: slow only from 48 MiB. Pre-registered change at 16-24 MiB: one step too low. L2 counters (Nsight Compute, 5 repeats) confirm: hit rate 95% -> 0.13% between 24 and 28 MiB; same buffer 24% hit at 48 MiB | 20 repeats per condition, shuffled, clocks pinned, alone on 20 SMs |
| [2026-12-19-memory-e5-e6-overhead](2026-12-19-memory-e5-e6-overhead/) | Memory with 1, 3, 5 tenants; a CPU memory job; profiling overhead; CUDA and PyTorch memory tracking (#19 E5, E6, Tier 1; #43 step 3) | 7.15 GB per tenant; time-slicing makes tenant 0's attention read 4.1x the DRAM (L2 evicted between turns), +5% time; CPU memory job: frame +6.0%, memory-bound kernels +42-62% (Spearman +0.72 with stall share); nsys +0.3%, SoC and memory tracking +0; CUDA events match nvidia-smi within 1.9% | clocks pinned, alone on 20 SMs, 1 capture per condition, 2 runs per overhead mode |
| [2026-12-19-input-period](2026-12-19-input-period/) | Alone on 20 SMs: misses against the input period T, at D = T and fixed D, two repeats (#43, #17, #16) | Service ~1.51 s (default governor): T = 1 and 1.5 s miss 40/40 at D = T, T = 2 and 5 s miss none; repeats give the same D = T counts; longer idle gives a slower frame (315 MHz at send at T = 5 s) | 2 independent repeats, 30-40 frames per cell, clocks not pinned |
| [2026-12-19-input-period-neighbours](2026-12-19-input-period-neighbours/) | Input period and deadline with two busy neighbours, time-slicing (#43, #17) | Frame takes ~4.5 s (alone ~1.5 s); D = T: 0/15 misses at T = 5, 7, 10, 14 s in both repeats; fixed D = 4.5 s: 9-15/15 (varies between repeats), D = 6 s: 0/15; GPU clock 1,386 MHz at every send, so no idle-clock penalty; neighbours in flight during >= 99.9% of every frame | 2 repeats x 4 cells x 15 frames |
| [2026-12-19-perturbation](2026-12-19-perturbation/) | Does profiling change the frame (#17 perturbation, #43)? | Pre-registered tolerance met on the 3 registered rounds (1, 2, 3b): +0.30-0.34% per mode, all 9 profiled run medians inside the unprofiled range +-0.5%; per-stream kernel order identical in all 9; overall start order differs (also within one mode); round 3 invalid (leftover service), replaced by 3b; Nsight Compute arm not tested | pre-registered; 3 runs per mode |
| [2026-12-19-frameglass-checks](2026-12-19-frameglass-checks/) | Do Frameglass's records mean what the viewer says (#43 checks)? | Markers, attach, scheduler (root), telemetry, identity, display threshold, evidence, frame history pass; attach's stop failed (fixed) and scheduler needs root | functional checks on the Thor |
| [2026-12-20-adr-replay](2026-12-20-adr-replay/) | Can Frameglass record which bytes each kernel of one frame touches, exactly, for any engine (#17 ADR, #43 step 9)? | Yes, as an on-demand NVBit replay: exact on vectoradd and the cache-history benchmark (every range, 0 records lost; negative control fails); llama frame: 360 flash_attn launches, 165.0 M records, 0 lost; flash_attn_tile reads ~38 MB per launch (> ~32 MiB L2). NVBit 1.8.2 on Thor ignores disabling instrumentation (its instr_count too): device gate | ground truth on 2 programs + 1 real frame; ~0.5 M records/s, so replays name kernels |
| [2026-12-20-lab-fa-l2-timeslice](2026-12-20-lab-fa-l2-timeslice/) | Lab trial 1 (pre-registered): does time-slicing lower flash_attn_tile's L2 hit rate through the neighbours' data or the switching itself (#43 step 9, #17 LAB)? | Mixed by the registered rule: busy llama neighbours 90.6%, compute-only neighbours (no memory traffic) 93.5%, idle 96.0% (one idle repeat 93.7%, likely overlapping another user's ncu batch): switching alone costs about half the drop. P1, P3 met; P2 (by 0.01), P4, P5 not met | 3 conditions x 3 repeats, seeded order; debugger step pending |
| [2026-12-24-camera-design-sensitivity](2026-12-24-camera-design-sensitivity/) | Do our camera settings decide whether the cameras meet their 33.3 ms deadline (memory isolation)? | Yes: with a real site camera's 481 KB keyframes, 30 CPU-decoded streams miss 53% of periods with no model running; with our 54 KB keyframes, under 1%. The hardware decoder ran 14 real streams with no drops, but it runs a GPU kernel per picture | functional, shared machine, CPU clocks not pinned, 2 rounds of about 4 s; raw data from round 2 |
| [2026-12-24-memory-isolation-1-llm-next-to-cameras](2026-12-24-memory-isolation-1-llm-next-to-cameras/) | Do an LLM and 14 cameras slow each other down on the Thor? | Yes, without missing deadlines: camera p99 8.7 -> 10.4 ms next to the LLM on 20 SMs (+20%), +5% on 8 SMs; LLM p99 +3 to 6% | step 1 of the memory-isolation protocol, 2 runs of 40 s per cell; also the VLAs alone and the memory latency curves; cause not shown yet |
| [2026-12-24-memory-isolation-2-edgepace-comparison](2026-12-24-memory-isolation-2-edgepace-comparison/) | Do we see the camera misses that EdgePace reports next to an LLM? | No: 0.7% of periods missed next to the LLM, 1.4% alone (EdgePace: about 9%); frames take 3% more CPU time | step 2, 5 pairs of 60 s; other programs on the cameras' cores caused nearly all misses |
| [2026-12-24-memory-isolation-3-traffic-caps](2026-12-24-memory-isolation-3-traffic-caps/) | How low can we cap each side's memory traffic before it misses its own deadline? | Cameras 40 GB/s (0.35% missed), LLM on 8 SMs 90 GB/s (p99 1,237 of 1,600 ms) | step 3, one run per level; the caps cost time themselves (camera period 8.6 -> 24.5 ms) |
| [2026-12-24-memory-isolation-4-pilot](2026-12-24-memory-isolation-4-pilot/) | Does the full memory-isolation experiment run without faults? | Yes, but other programs disturbed 12 of the 15 usable runs, so its timings do not count | step 4, 2 rounds of all arms, 60 s each |
| [2026-12-24-memory-isolation-5-main-experiment](2026-12-24-memory-isolation-5-main-experiment/) | Do an LLM and cameras slow each other down through memory? | Yes, by a few percent, without misses: camera p99 +5% (LLM on 8 SMs) or +17% (20 SMs), LLM p50 +2% or +5%; arithmetic neighbours cause almost none of the typical slowdown | step 5, all arms, 10 rounds of 60 s; software caps cost far more than they save |

## What a folder holds

```
README.md        question, answer up front, figures, caveats, how to rebuild
cells.csv        one row per cell: settings and provenance (raw_dir points at the logs)
requests.csv     one row per request; `tenant` 0 is the measured one, 1, 2, ... its neighbours
co_tenants.csv   other GPU processes seen when each measured request was sent
power.csv        GPU and board watts, GPU clock and (if sampled) memory clock, one row per sample (100 Hz)
gpu_util.csv     GPU load, one row per sample (10 Hz)
preflight.csv    GPU load sampled before each cell started, one row per sample
manifests/       each cell's manifest.json, verbatim (skipped cells too)
figures/         drawn from the tables by a harness command; never edited by hand
```

Every table has a `cell` column to join on. Times are the harness's raw monotonic
seconds: subtract a cell's first `t_arrival` to plot. An empty field means the value
was not recorded. Units are in column names (`_s`, `_ms`, `_w`, `_mhz`, `_pct`).

## Making one

```bash
# 1. run cells (raw logs go to /data/projects/rohan/runs/<experiment>/<cell>-<timestamp>/)
uv run python -m harness.controller configs/<experiment>.toml
# 2. copy the cells that answer the question into a results folder
uv run python -m harness.collect /data/projects/rohan/runs/<experiment>/<cells...> -o results/<date>-<question>
# 3. compute and draw
uv run python -m harness.compare results/<date>-<question>          # any cells: table + miss-rate curves
# (harness.plot_tenancy was removed; compare prints the multi-tenant table too)
# 4. write README.md: the question, the answer, the figures
```

To compute something new in Python:

```python
from pathlib import Path
from harness import results
from harness.report import miss_rate_at

r = results.load(Path("results/2026-11-19-space-multitenancy-initial"))
for cell in r.cells:
    records = r.records(cell["cell"])  # RequestRecord objects; .latency_s, .missed
    print(cell["sharing"], cell["load"], miss_rate_at(records, 2.5))
```

The tables are plain CSV, so `csv`, numpy or pandas read them directly too.
Keep a folder under about 50 MB; past that, switch `power.csv` to Parquet.

## Known errors in saved cells

**Our own server in `co_tenants` (#26).** Before the fix for #26, a cell with
`placement = "container"` left out only the PID of the `docker run` client. nvidia-smi
reports the host PID of the server inside the container, so each record of such a cell
also lists our own llama-server. Every saved cell with records in this folder has the
error: all of them ran in a container. Cells run before the fix on the Thor have it too,
including the S4 cells (#14) started before the fix was merged.

A cell has the error if its placement is `container` and its manifest has no
`co_tenants_excluded_pids`. To list the affected cells here:

```bash
python3 - <<'PY'
import csv, json, pathlib
for cells in sorted(pathlib.Path("results").glob("*/cells.csv")):
    for row in csv.DictReader(cells.open()):
        manifest = cells.parent / "manifests" / f"{row['cell']}.json"
        fixed = manifest.exists() and "co_tenants_excluded_pids" in json.loads(manifest.read_text())
        if row["placement"] == "container" and not fixed:
            print(cells.parent.name, row["cell"])
for manifest in sorted(pathlib.Path("results").glob("*/raw/*/manifest.json")):
    m = json.loads(manifest.read_text())
    if m.get("tenancy", {}).get("placement") == "container" and "co_tenants_excluded_pids" not in m:
        print(manifest.parts[1], manifest.parent.name)
PY
```

No correction is made in `results/`, and the raw records stay as they are. No answer in a
folder README uses `co_tenants`: the miss causes and `neighbour_overlap_s` come from the
neighbours' request logs, and `compare` does not read it. Only the
printed `n_co_tenants` and `co_tenants` columns (`harness.report`) count one process too
many. When you read them for an affected cell, our own server is the only `llama-server`
in an alone cell. In the saved three-tenant cells it is the `llama-server` with the
highest PID, because tenant 0 starts last; that is an inference, not a recorded fact.
