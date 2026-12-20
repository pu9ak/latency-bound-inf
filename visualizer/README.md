# visualizer (Frameglass)

Kernel-level profiles of a served frame, saved so we can come back to them, and compared two at a time.

Status: **GPU sharing comparison demo done** (#17): capture, bundle, a local viewer, a compare view
for two captures, and a static report that opens without a server. The rest of the Frameglass
roadmap (attach, NCU/address repeats, memory views from #19, public run library) is in the
follow-up issue linked from #17.

## The idea

A frame that misses its deadline is a few thousand kernels on two CUDA streams. To say *why* it
missed, we need to see where the time went: which kernels, how long, where the GPU sat idle
("bubbles", after Hazy Research's [No Bubbles](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles)
and [TP-Llama](https://hazyresearch.stanford.edu/blog/2025-09-28-tp-llama-main) posts), and later what
the warps were stalled on. Every capture is saved as a **bundle**, with notes on what we concluded,
so we can compare alone vs. partitioned vs. time-sliced, or before vs. after a change.

## Use

```bash
# capture 5 frames of one fixed tile, alone (model load and warm-up are not traced)
uv run python -m visualizer.capture configs/space_multitenancy.toml --name alone --notes "why"

# same, with neighbours and GPU sharing taken from a cell of that config
uv run python -m visualizer.capture configs/space_multitenancy.toml --name part-3 \
    --cell now-n3-saturating-partitioned

# extra llama-server flags
uv run python -m visualizer.capture configs/space_multitenancy.toml --name fa-off \
    --server-arg=--flash-attn --server-arg=off

# another serving stack: capture follows the config's [serving] table, as the controller does.
# Stack B (LeRobot SmolVLA / pi0.5) runs the policy in process, so a worker
# (visualizer.capture_worker) runs it under nsys, in the stack's own Python environment
uv run python -m visualizer.capture configs/stack_b.toml --cell smolvla-T1-repeat --name smolvla \
    --frames 5 --period 1 --python /data/projects/pulak/envs/lerobot/bin/python

# on a busy GPU: check that a capture works; the bundle says it is not valid for timing
uv run python -m visualizer.capture CONFIG --name check ... --allow-busy-gpu

# capture the two GPU sharing captures of #14 (6-SM MPS partition vs. three-way time-slicing)
uv run python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-busy \
    --name fg-6sm-busy --period 10 --deadline 4.5 --cuda-trace software

# browse every saved bundle (then open http://127.0.0.1:8765); tick two to compare
uv run python -m visualizer.serve

# compare two bundles in the terminal (every difference is B - A)
uv run python -m visualizer.compare <bundle dir A> <bundle dir B> [--deadline-ms 4500] [--json]

# a static report of some bundles, to open from the file system or any static host
uv run python -m visualizer.export --out <dir> <bundle dir> [<bundle dir> ...]

# check a static report in a headless browser against its own data (screenshots + checks.json)
uv run --with playwright python visualizer/scripts/browser_check.py <dir> <id A> <id B> --out <dir>

# the Thor's memory speeds (#19 Step 1): L1/L2/DRAM latency (pointer chase), L2/DRAM bandwidth
# (read, copy); raw repeats to CSV, then medians offline. Quiet GPU, ideally after sudo jetson_clocks
uv run python visualizer/scripts/thor_memory_speeds.py --out /data/projects/rohan/runs
uv run python visualizer/scripts/thor_memory_speeds.py --summary <run dir>/thor_memory_speeds.csv

# #19 block map: the ggml allocator's plan of every graph (allocdebug llama.cpp copy, see
# results/2026-12-18-memory-first-look), attached to a capture as memory_plan.json and
# memory_events.csv; rebuild the bundle and the capture's page shows a Memory plan section
GGML_ALLOC_REPLAN=1 uv run python visualizer/scripts/ggml_alloc_trace.py CONFIG \
    --server-bin /data/projects/rohan/src/llama.cpp-allocdebug/build/bin/llama-server --out RUN_DIR
uv run python -m visualizer.memory_plan RUN_DIR/server.log --out <bundle dir>

# rebuild a bundle after changing bundle.py or adding ncu results
uv run python -m visualizer.bundle /data/projects/rohan/profiles/<bundle id>

# Nsight Compute on the top kernel groups (#19 Step 3; root). First plan exact launches (no root):
# ncu picks launches by name and number, so the plan gives each group's launch number in the
# program ncu runs (one llama-mtmd-cli frame), from an nsys trace of it.
uv run python visualizer/scripts/ncu_plan.py configs/frameglass_demo_20sm.toml <bundle dir> --top 12
# then one repeat per condition, saved as <bundle>/ncu/<repeat>/ (cold: caches flushed, alone;
# warm: no flushes; under MPS ncu runs as --mps control and counts every client: device-wide)
sudo .venv/bin/python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n1-alone \
    --name alone-r1 --ncu-into <bundle dir> --ncu-mode cold --ncu-plan <bundle dir>/ncu/plan.json
uv run python visualizer/scripts/ncu_memory.py --csv OUT.csv --weights <bundle dir> <bundle dir>...
uv run python visualizer/scripts/ncu_bytes_check.py OUT.csv   # bytes vs kernel shapes

# memory over time: CUDA allocations (nsys) or the PyTorch caching allocator (in-process engines)
uv run python -m visualizer.capture CONFIG --cell CELL --name NAME --cuda-memory-usage
uv run python -m visualizer.capture configs/stack_b.toml --cell smolvla-T1-repeat --name NAME \
    --python /data/projects/pulak/envs/lerobot/bin/python --memory-history

# a prepared service (#43 attach): nsys cannot attach to a running process on Linux, so start the
# service under nsys once, capture from it as often as needed, and stop it when done
uv run python -m visualizer.capture CONFIG --serve svc
uv run python -m visualizer.capture CONFIG --attach svc --name NAME --frames 5 --period 3
uv run python -m visualizer.capture --stop svc

# extra records in a capture: OS thread switches (--os-scheduler); the harness's own device
# samplers, power, clocks and GPU load (--device-samples); a harness cell imported for reference
uv run python -m visualizer.capture CONFIG --name NAME --os-scheduler --device-samples
uv run python -m visualizer.telemetry <bundle dir> --cell <harness cell dir>

# input period and deadline: misses/scheduled against T from harness cells, every repeat,
# D = T apart from fixed D, counts and frame history (static page)
uv run python -m visualizer.period --out DIR --fixed-d 1.5 2.0 <cells or folders of cells>

# checks: identity (two processes, same-name kernels, a dropped marker), display threshold,
# and a report's numbers in headless Chromium (14 checks, including the Evidence rule)
uv run python visualizer/scripts/identity_check.py --out DIR [--drop-marker 3]
uv run --with playwright python visualizer/scripts/threshold_check.py REPORT A B --out DIR

# ADR address-trace replay (#17 ADR, NVBit; only when a question needs addresses). Replays one
# saved frame with the bundle's engine through capture_worker; the NVBit tool (visualizer/adr/,
# build into ~/.cache/lbi-adr/adr-<source hash>.so with cmake >= 3.29, see its CMakeLists.txt)
# traces only that frame, only the named kernels. Footprints (32-byte sectors per launch),
# allocation lifetimes and a loss count per CUDA process; times are not measurements.
uv run python -m visualizer.adr configs/frameglass_demo_20sm.toml --into BUNDLE --cell CELL \
    --frame 2 --kernel-regex flash_attn
uv run python -m visualizer.adr --summary BUNDLE/adr/<run>
# warp-time mode: each traced warp's start, end (%globaltimer, clock64), SM and exits, written
# by the warps into a device table (no host traffic while a kernel runs; about 5 us of hooks per
# warp, the same in every replay); compare two replays: placement, start order, durations
uv run python -m visualizer.adr CONFIG --into BUNDLE --cell CELL --frame 2 --mode warp-time \
    --kernel-regex flash_attn_tile
uv run python visualizer/scripts/warp_compare.py RUN_A/pid-<pid> RUN_B/pid-<pid>

# LAB: a pre-registered trial (#17 LAB). Commit the trial file first (lab/<id>.toml: question,
# evidence, conditions, measurement, repeats, seed, predictions); run refuses it otherwise.
uv run python -m visualizer.lab run lab/<id>.toml       # shuffled, resumable, yields to Codex
uv run python -m visualizer.lab result lab/<id>.toml    # registered statistic, each prediction

# #19 microbenchmarks and analyses (raw CSV + meta.json; statistics offline)
uv run python visualizer/scripts/cache_history.py --out DIR      # cache history / buffer footprint
uv run python visualizer/scripts/thor_memory_speeds.py --out DIR --mps-sms 6   # Step 1 on 6 SMs
uv run python visualizer/scripts/overhead.py --unprofiled <cell dir>... --captures <bundle>...
```

Bundles live in `/data/projects/rohan/profiles/<YYYYmmdd-HHMMSS>-<name>/` (heavy, not in git):
`profile.nsys-rep` and `profile.sqlite` (raw, never changed), `frames.jsonl` (client side),
`meta.json`, `server.log`, `bundle.json` (what the viewer reads), `notes.md` (ours),
`gpu_clock.csv` (the GPU clock every 20 ms while tracing, from 2026-12-19), and `ncu/<repeat>/`
once Nsight Compute has run. With `--memory-history`: `memory_snapshot.pickle`, and from it
`memory_events.csv` and `memory_plan.json`.

**Frames.** A bundle matches kernels to frames by an NVTX range "frameglass frame <i>" when the
measured process writes one (the in-process worker does), else by each frame's send and finish
times on the trace clock (the client's CLOCK_MONOTONIC times through nsys's session start), else,
for older captures, by gaps between kernels in order (inferred). `frame_match` says which, how
many kernels fell outside every frame, and whether the result agrees with the order split.

**Estimates and imports.** "SMs busy" in the timeline is an estimate from each launch's blocks;
no per-SM counter exists. Harness device samples are drawn only when they come from the
capture's own run on CLOCK_MONOTONIC; anything else is listed separately with the reason. A
single launch never shows an L2 rate: its value is unknown even when its group has one from a
separate Nsight Compute run.

**GPU clock.** The default governor lowers the GPU clock whenever the GPU idles: with idle
neighbours and a period between frames, every frame started at 315 MHz for about 150 ms
(2026-12-19). The bundle gives each kernel launch the clock at its start (`gpu_clock.csv` aligned
to the trace by nsys's session start in the system clock), the timeline has a clock lane, and the
compare view reports the clock during the selected group's launches. A capture warns when the
clock fell below 1,386 MHz while a frame was in flight. Pin clocks (`jetson_clocks`, then
`--restore`) when comparing a lone tenant with a busy GPU.

DRAM traffic needs root on the Thor: run the capture as root with `--soc-metrics` (SoC metric set
`t264`: DRAM read/write throughput by source, % of peak, every ~30 µs, device scope). Under sudo the
traced server is kept root (`--run-as=root`) so MPS serves it with the neighbours. `--gpu-metrics`
works too, but the Thor's GPU metric set has no DRAM or L2 metric. SoC sampling can start seconds
after the trace; the bundle records each frame's coverage and the viewer shows it.

Before it starts anything, `capture` samples total GPU load for the config's `preflight_window_s`.
If a sample is above `gpu_load_limit_pct` it stops with exit status 3 and says so; it never traces
a busy GPU and never skips quietly. `--deadline` stores D (from request send) for the viewer.

Links: `#<bundle id>&frame=<i>` opens one capture at a frame;
`#compare=<id A>,<id B>&kernel=<name>|<grid>|<block>&frame=<i>` opens a comparison with a kernel
group selected. Both work in the served viewer and in a static report.

## Files

| file | does |
|---|---|
| `capture.py` | starts the config's serving stack under `nsys launch` (llama-server itself, or a worker for an in-process engine), warms up, traces N frames, exports, bundles |
| `capture_worker.py` | the traced process for an in-process engine (LeRobot policies): loads it, warms up, waits for tracing, sends the frames |
| `bundle.py` | nsys SQLite (+ ncu CSVs) → `bundle.json`: frames, kernels (columnar), families, streams, context switches |
| `compare.py` | two bundles → frame times, misses at D, busy/idle/switched-out time, family and kernel-group deltas, memory (or why unknown) |
| `serve.py` | local server: lists bundles, serves them and their comparisons, saves notes |
| `export.py` | static report: viewer + data.js (bundles and every comparison) + sources.json (SHA-256 of the raw files) |
| `viewer/` | the page: library, frame breakdown, kernel timeline with idle bubbles and context switches, top kernels, notes, compare view |
| `scripts/browser_check.py` | opens a static report in headless Chromium and checks the shown numbers against its data |
| `memory_plan.py` | allocdebug log → `memory_events.csv` (#19 format) and `memory_plan.json` (block map: every tensor's address and lifetime per graph, peak and reserved per buffer) |
| `scripts/thor_memory_speeds.{cu,py}` | #19 Step 1: pointer-chase latency and read/copy bandwidth across sizes, raw repeats with the GPU clock |
| `ncu.py` | Nsight Compute repeats of a bundle: raw values per launch, expected memory time (Step 1 bandwidths, a lower bound), memory stall share (an upper bound), out-of-range counters as unknown |
| `torch_memory.py` | PyTorch allocator snapshot → `memory_events.csv` and per-frame block-map plans |
| `scripts/ncu_plan.py`, `ncu_memory.py`, `ncu_bytes_check.py` | launch plan for ncu; per-group memory table; bytes against kernel shapes and the miss estimate against the counter |
| `scripts/cache_history.{cu,py}` | cache history test: consumer time after a producer touched N bytes of the same or another buffer (prediction recorded in the file) |
| `scripts/overhead.py` | frame-time overhead of nsys, SoC metrics and CUDA memory tracking against unprofiled runs |
| `scripts/cpu_memory_hog.c` | measured CPU memory-bandwidth load (#19 E6) |
| `telemetry.py` | harness device samples in a bundle: one series per (run, source, metric); overlay only with run identity and clock alignment |
| `period.py` | input period and deadline page from harness cells |
| `scripts/identity.cu`, `identity_check.py` | identity workload and its verifier (#17) |
| `scripts/threshold_check.py` | display-threshold check of the compare view (#17) |
| `scripts/slowdown_vs_stalls.py`, `ncu_spread.py`, `tenants_memory.py`, `cuda_memory_check.py` | #19 analyses |
| `adr.py`, `adr/` | ADR replay: NVBit tool (frame window via an arm file, sector footprints, allocations, loss count, device gate) and the replay driver for any harness engine |
| `lab.py` | LAB trials: pre-registration check, shuffled resumable runs, registered statistic and predictions |
| `scripts/neighbours_check.py`, `cache_history_ncu.py` | neighbour activity during tenant 0's frames; cache-history L2 counters |
| `scripts/ncu_top_kernels.sh` | older: Nsight Compute on the first launches of a bundle's top kernel names (root) |

## What to trust

- **Measured** (nsys/CUPTI): kernel start/end, grid, block, registers, shared memory, stream, memcpys.
- **Serving stack**: `meta.json` → `serving` (engine, client, protocol) and, for an in-process engine,
  `worker` (the engine's settings: policy, checkpoint, dtype). Kernel families follow llama.cpp and
  PyTorch kernel names; stream names ("vision encoder", "language model") are a llama.cpp rule, other
  engines show the stream number.
- **Memory plan** (block map): the allocator's plan from its own log, in a separate run of the same
  model, tile and prompt, joined to the capture by configuration, not by kernel. Its x axis is plan
  order (graph nodes), not time; it shows where tensors live, not which bytes kernels touch.
- **GPU clock**: `meta.json` records the clock and its governor and limits (`min_freq`, `max_freq`)
  before and after the trace. Anyone with root can pin the clock for the whole Thor (a labmate's
  DVFS sweep held it at 315 MHz on 2026-12-18), so the bundle warns when the clock or its limits
  moved during the capture, or when the clock was capped below the usual 1386 MHz.
- **Validity**: `meta.json` → `valid_for_timing` is false for an `--allow-busy-gpu` capture, and its
  bundle carries a warning. Use such a capture to check that things run, never for times or DRAM.
  Under MPS the capture uses nsys's software CUDA trace (`--trace=cuda-sw`), because the hardware
  trace records no kernels for an MPS client. Software timestamps cost more for each kernel, so
  compare kernel times only between captures with the same `meta.json` → `cuda_trace`.
- **Modeled**: blocks per SM and waves come from an occupancy model (warps, registers, shared
  memory, block limit), not a counter. The viewer says so.
- **Labelled by rule**: the stream that runs the patch embedding (`im2col`) is the vision encoder;
  kernel families come from name patterns in `bundle.py`.
- Frames are matched to the client's requests by order, not by timestamp (an inferred match).
- **GPU context switches** (nsys `--gpuctxsw`, no root needed): an interval from a save of the traced
  process's context to its next restore. Under time-slicing these are the slices given to neighbours.
- **Comparisons** group launches by kernel name and launch shape (grid, block) before any threshold,
  and measure time per frame as the union of the group's kernel intervals, so overlap counts once.
- **Memory counters need root on the Thor** (`ERR_NVGPUCTRPERM`): nsys GPU metrics, SoC metrics
  and Nsight Compute all refuse an unprivileged user. Without them the compare view shows L2 and DRAM
  as unknown, with that reason, never as zero. With `--soc-metrics` the compare view shows each kernel
  group's DRAM throughput from the samples inside its launches: device-wide, and under time-slicing
  also inside tenant 0's own slices (tenant 0's traffic alone). nsys symbol downloads hang on the Thor
  (`debuginfod.ubuntu.com` does not answer); `capture` turns them off.
- **ncu numbers** are from the first launches of each kernel name in a single `llama-mtmd-cli` frame,
  at ncu's locked clock (about 1,070 MHz), so times are longer than nsys's: `flash_attn_tile` takes
  46 ms under ncu vs 36 ms in the real run, which fits a ~30% higher clock (not measured). For kernels that run at many shapes (`k_bin_bcast`, `mul_mat_q`, `norm_f32`) the first
  launches are not typical; `flash_attn_tile` runs at one shape and is. On the Thor, ncu's DRAM
  counter reads 0% even for kernels that miss L2 entirely, so DRAM traffic needs nsys `--soc-metrics`.
