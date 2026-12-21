# Frameglass GPU sharing comparison: 6-SM MPS partition vs. three-way time-slicing (#17, #14 step 8, 2026-12-17/18)

**Question (#17, GPU sharing comparison demo; #14 trace check):** With three busy tenants on the 20-SM
boot, where does tenant 0's frame time go on its own 6-SM MPS partition (A), and where does it go
when the three tenants time-slice the whole GPU (B)? Does the DRAM traffic of the largest kernel differ?

**Answer.** Numbers come from [`command-output/compare.txt`](command-output/compare.txt) (timing pair)
and [`command-output/compare-soc.txt`](command-output/compare-soc.txt) (DRAM pair). Each capture
traced 5 frames; the first is left out.

- **Frame time is the same.** Median of the 4 frames used: A 4528.7 ms, B 4564.9 ms (+36.2) in the
  timing pair; A 4509.9 ms, B 4557.6 ms (+47.8) in the DRAM pair. At D = 4.5 s from request send,
  A misses 3 of 4 frames and B misses 4 of 4 in both pairs. Every frame was answered. This repeats
  the pilot (about 4.4 s and 4.5 s on 20 SMs, #14).
- **Why the two modes come out the same.** Time-slicing gives the whole GPU (20 SMs) to one tenant at
  a time, about 2 ms per turn. Tenant 0 gets about one turn in three: it holds the GPU for 1453.3 ms of
  its 4357.1 ms frame, and the two neighbours hold it for 2751.5 ms. 20 SMs make tenant 0's work
  about 3 times faster than 6 SMs, and one turn in three makes it 3 times slower. The two cancel.
  A third of 20 SMs is about 6 SMs.
- **Why the kernels look faster when time-sliced.** nsys records when a kernel starts and when it
  ends. A kernel that is paused while a neighbour has its turn still looks "running".
  `flash_attn_tile` (4096 x 256, 27 launches per frame) is open for 2873.5 ms per frame in B, but it
  holds the GPU for only 1014.9 ms of that. On its own 6 SMs (A) it runs for 3204.6 ms. So a
  time-sliced kernel time is not a compute time. The viewer shows both: "ms/frame" and "on the GPU".
- **DRAM does not explain the result.** `flash_attn_tile` (the vision encoder's attention, one
  launch per layer) uses a small part of peak DRAM throughput in every condition. % of peak
  sustained, SoC samples inside the kernel's launches, **frames 2–4 only** (see "SoC counter
  delay" below), from [`command-output/dram-frames-2-4.txt`](command-output/dram-frames-2-4.txt):

  | `flash_attn_tile` 4096 x 256 | GPU DRAM read | GPU DRAM write | samples | whose traffic |
  |---|---:|---:|---:|---|
  | tenant 0 alone on 6 SMs, clocks pinned (MPS, neighbours idle) | 2.44 | 2.38 | 330,253 | tenant 0 only (nothing else runs) |
  | tenant 0 alone on 20 SMs (B, inside its own time slices) | 9.93 | 9.25 | 105,168 | tenant 0 only |
  | A: three tenants on 6 SMs each, at the same time | 9.62 | 8.02 | 332,137 | all three tenants (device-wide) |
  | B: three tenants time-slicing | 10.50 | 9.50 | 303,330 | whichever tenant holds the GPU (device-wide) |

  In plain words: alone on 6 SMs, tenant 0's attention kernel reads about 2.4% of peak. With all
  20 SMs during its own turns, it runs about 3.1 times faster (1014.9 ms on the GPU against
  3185.3 ms on 6 SMs). The same bytes in a third of the time would give about 7.7%; the
  measurement is 9.9%. The extra 2.2 points are not explained: the neighbours' turns may push
  tenant 0's data out of the L2, or the default governor's memory clock may change the scale
  (caveat below). Three tenants on 6 SMs each at the same time read about 9.6%, more than three
  times 2.4 (7.3). No condition comes near the DRAM limit. Most of this
  kernel's data probably stays in the 32 MiB L2 (not measured: Nsight Compute was not run).

  Per frame: [`command-output/flash-attn-by-frame.csv`](command-output/flash-attn-by-frame.csv).
- **The clock governor slows a lone tenant.** With the neighbours idle and the default governor,
  the GPU clock is 315 MHz for the first 141–163 ms of every frame, then 1386 MHz
  ([`gpu_clock.csv`](captures/20261219-002427-fg-6sm-idle-podgov/gpu_clock.csv), 20 ms samples).
  The governor lowers the clock in the 10 s between frames and takes about 160 ms to raise it.
  Frame time: 4,456.8–4,463.5 ms with the default governor, 4,328.7–4,330.2 ms with
  `jetson_clocks` (131 ms, 3% faster). `jetson_clocks` also pins the CPU and memory clocks, so
  the 131 ms is not all GPU ramp-up. With busy neighbours the GPU never idles, and the clock was
  1386 MHz before and after each capture.

## The captures and their links

| | capture | sharing | verified SMs | collected | raw files |
|---|---|---|---|---|---|
| A | [`20261217-010105-fg-6sm-busy`](captures/20261217-010105-fg-6sm-busy/) | MPS [6, 6, 6], busy neighbours | 6 of 20 (MPS `lspart`; nsys agrees) | CUDA trace, GPU time slices | in the folder |
| B | [`20261217-010301-fg-timeslice-busy`](captures/20261217-010301-fg-timeslice-busy/) | time-slicing, busy neighbours | whole GPU, 20 | same | in the folder |
| A, DRAM | [`20261218-145336-fg-6sm-busy-soc2`](captures/20261218-145336-fg-6sm-busy-soc2/) | MPS [6, 6, 6], busy neighbours | 6 of 20 | same + SoC DRAM (root) | on the Thor; SHA-256 in `raw-files.sha256` |
| B, DRAM | [`20261218-151118-fg-timeslice-busy-soc2`](captures/20261218-151118-fg-timeslice-busy-soc2/) | time-slicing, busy neighbours | whole GPU, 20 | same + SoC DRAM (root) | on the Thor; SHA-256 in `raw-files.sha256` |
| A, idle, DRAM, default governor | [`20261219-002427-fg-6sm-idle-podgov`](captures/20261219-002427-fg-6sm-idle-podgov/) | MPS [6, 6, 6], idle neighbours | 6 of 20 | same + SoC DRAM (root) + GPU clock every 20 ms | on the Thor; SHA-256 in `raw-files.sha256` |
| A, idle, DRAM, clocks pinned | [`20261219-002803-fg-6sm-idle-pinned`](captures/20261219-002803-fg-6sm-idle-pinned/) | MPS [6, 6, 6], idle neighbours | 6 of 20 | same | on the Thor; SHA-256 in `raw-files.sha256` |

The DRAM captures' raw files are under `/data/projects/rohan/profiles/<capture>/` on the Thor. Each
`profile.sqlite` is about 0.9 GB (about 25 million SoC samples), too large for git.

Open the static report from a checkout ([`report/index.html`](report/index.html), no server needed):

- Tenant 0 alone on 6 SMs (pinned) against time-slicing, frame 2, with the DRAM lane:
  `report/index.html#compare=20261219-002803-fg-6sm-idle-pinned,20261218-151118-fg-timeslice-busy-soc2&kernel=flash_attn_tile|4096|256&frame=2`
  (browser check: [`browser-check-idle/`](browser-check-idle/), 13 of 13 pass).
- Comparison (timing pair), `flash_attn_tile` selected:
  `report/index.html#compare=20261217-010105-fg-6sm-busy,20261217-010301-fg-timeslice-busy&kernel=flash_attn_tile|4096|256&frame=1`
- **Memory view example** (DRAM pair, `flash_attn_tile` selected, with the DRAM lane):
  `report/index.html#compare=20261218-145336-fg-6sm-busy-soc2,20261218-151118-fg-timeslice-busy-soc2&kernel=flash_attn_tile|4096|256&frame=1`
- One capture: `report/index.html#<capture>&frame=1`.

[`report/sources.json`](report/sources.json) gives the SHA-256 of every capture's files, including
the raw files kept on the Thor. Headless Chromium checks of the report against its own data:
[`browser-check/`](browser-check/) (timing pair) and [`browser-check-soc/`](browser-check-soc/)
(DRAM pair), each with `checks.json`, `compare.png` and `single.png`.

## Settings

- **Code:** the timing pair ran `capture.py` at `1cd1b1c`; the DRAM captures at `e3b5b94`
  (`--soc-metrics`, `--soc-settle 30`, root with `--run-as=root`). All bundles here were rebuilt with
  the `bundle.py` of the commit that adds them.
- **Config:** [`frameglass_demo_20sm.toml`](frameglass_demo_20sm.toml), cells `fg-n3-6sm-busy`,
  `fg-n3-timeslice-busy` and `fg-n3-6sm-idle`.
- **Device:** 120W power mode, GPU power-gating mask 512, 20 SMs (MPS `gpu_sms`). The busy captures
  ran with the default governor; the clock was 1386 MHz before and after each
  (`gpu_clock_mhz_before/after`), with no samples in between. The idle captures (`ebb0e1b`) record
  the clock every 20 ms (`gpu_clock.csv`). For `fg-6sm-idle-pinned`, `jetson_clocks` pinned the
  clocks (GPU 1386 MHz, memory 4266 MHz) and `jetson_clocks --restore` put the saved limits back
  afterwards (GPU 315–1386, memory 665–4266 MHz, checked).
- **Tenant 0:** Gemma 3 4B QAT Q4_0 on the host llama-server `/data/projects/rohan/src/llama.cpp` (the
  build of S4 rep1, not the faster `9d7b2d7` of `2026-12-10-build-ab-20sm`), under
  `nsys launch --trace=cuda-sw,nvtx --cuda-graph-trace=node`, with `--gpuctxsw=true` at `nsys start`.
  The DRAM captures add `--soc-metrics=true --soc-metrics-set=t264` and wait 30 s before the first
  traced frame, so SoC sampling covers every frame. One tile (`00000`), one-token answer, 3 warm-up
  frames, then 5 frames every 10 s.
- **Neighbours:** tenants 1 and 2 in containers (`lbi-llama-server:v1`). Busy neighbours keep a request
  running for the whole capture, without errors (`background-*.jsonl`). Idle neighbours load the model
  and send nothing.
- **Time origin and D:** frame time is client send to last token (`frames.jsonl`). D = 4.5 s from
  request send; a capture has no mailbox, so send is arrival.
- **Other GPU jobs:** each capture's preflight passed (peak 1–4% over 20 s, `meta.json` → `preflight`).
  Labmates ran GPU jobs in bursts during the session, which the preflight cannot see. So every
  bundle checks the GPU time slices: a process other than tenant 0 and its neighbours on the GPU is a
  warning. A capture with that warning was deleted and run again. No capture here has it.

## How the memory measurement was found

- An unprivileged user gets none of nsys GPU metrics, nsys SoC metrics or Nsight Compute on the Thor
  (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly: 1`).
- Under sudo, nsys starts the traced program as the invoking user. Under MPS it then waits forever for
  the root MPS server, because MPS serves one user at a time. `capture.py` passes `--run-as=root`.
- The Thor's GPU metric set has no DRAM or L2 metric (only clocks, copy engines, GR/SM/tensor
  activity and warps in flight). The SoC metric set `t264` has DRAM read and write throughput by source
  (GPU, CPU, all), at the memory controller. This folder uses it.
- SoC sampling starts about 19 s after the trace. A first DRAM pair on 2026-12-17 had no samples for
  its first two frames, and its MPS capture shared the GPU with another job (993 slices of a
  `python` process). It is replaced by the 2026-12-18 captures here. Its raw files stay on the Thor
  (`20261217-012706-fg-6sm-busy-soc`, `20261217-012935-fg-timeslice-busy-soc`).

## SoC counter delay

In both idle captures, whole-chip DRAM throughput stays at its idle level (0.72–0.80% read) for the
first two traced frames, then rises and falls with every frame from frame 2 on
([`command-output/soc-dram-timeline.txt`](command-output/soc-dram-timeline.txt), 5 s windows). The
kernels of frames 0 and 1 ran normally (3185 ms of `flash_attn_tile` each). The busy MPS capture
also rises after about 45 s (6.8% → 9.2%). So the DRAM table uses frames 2–4 for every capture;
the compare view still averages frames 1–4. The cause is not known. Smallest check: run a kernel
with known traffic (the Step 1 stream read, #19) under `nsys --soc-metrics` for 90 s and see when
the counters respond.

## Caveats

- SoC DRAM "% of peak" may be relative to the memory clock at that moment. The pinned capture ran
  at 4266 MHz; the default-governor captures did not record the memory clock. The default-governor
  idle capture reads 3.05% against 2.44% pinned for the same work.
- One capture per condition per pair, 4 frames used each: no repeat inside a pair. These are trace
  evidence for #14, not a replacement for its 60-frame cells.
- GPU DRAM traffic is device scope. Only "tenant 0 alone" rows isolate tenant 0: the idle-neighbour
  MPS capture, and tenant 0's own time slices under time-slicing.
- Under MPS the clients share the MPS server's context, so GPU time slices do not show exclusive use.
  The "on the GPU" time applies to time-slicing only.
- Frames are matched to client requests by order (an inferred match), as in every bundle.
- The stream labels ("vision encoder", "language model") come from a rule (the stream that runs
  `im2col`), not from the model.

## Rebuild

```bash
R=results/2026-12-17-frameglass-gpu-sharing; C=$R/captures
A=20261217-010105-fg-6sm-busy; B=20261217-010301-fg-timeslice-busy
SA=20261218-145336-fg-6sm-busy-soc2; SB=20261218-151118-fg-timeslice-busy-soc2
uv run python -m visualizer.bundle $C/$A          # the timing pair: raw files are in the folder
uv run python -m visualizer.bundle $C/$B
# the DRAM captures: rebuild where the raw files are, then copy bundle.json here
uv run python -m visualizer.bundle /data/projects/rohan/profiles/$SA
uv run python -m visualizer.compare $C/$A $C/$B --top 25 > $R/command-output/compare.txt
uv run python -m visualizer.compare $C/$SA $C/$SB --top 25 > $R/command-output/compare-soc.txt
uv run python -m visualizer.export --out $R/report $C/*
IG=20261219-002427-fg-6sm-idle-podgov; IP=20261219-002803-fg-6sm-idle-pinned
uv run python visualizer/scripts/kernel_by_frame.py --kernel 'flash_attn_tile|4096|256' \
    $C/$A $C/$B $C/$SA $C/$SB $C/$IG $C/$IP > $R/command-output/flash-attn-by-frame.csv
uv run python visualizer/scripts/dram_by_frames.py $R/command-output/flash-attn-by-frame.csv \
    --frames 2,3,4 > $R/command-output/dram-frames-2-4.txt
P=/data/projects/rohan/profiles   # needs the raw profile.sqlite files
uv run python visualizer/scripts/soc_dram_timeline.py $P/$SA $P/$SB $P/$IG $P/$IP \
    > $R/command-output/soc-dram-timeline.txt
uv run python -m visualizer.compare $C/$IP $C/$SB --top 25 \
    > $R/command-output/compare-idle-pinned-vs-timeslice.txt
uv run --with playwright python visualizer/scripts/browser_check.py $R/report $SA $SB \
    --kernel 'flash_attn_tile|4096|256' --frame 1 --out $R/browser-check-soc
```

Capture again on the Thor with the GPU quiet (about 2 minutes each; about 4 with SoC metrics):

```bash
uv run python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-busy \
    --name fg-6sm-busy --frames 5 --period 10 --deadline 4.5 --cuda-trace software
# with DRAM (root); cells fg-n3-6sm-busy, fg-n3-timeslice-busy, fg-n3-6sm-idle
sudo .venv/bin/python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-idle \
    --name fg-6sm-idle-pinned --frames 5 --period 10 --deadline 4.5 --cuda-trace software \
    --soc-metrics --soc-settle 30    # after: sudo jetson_clocks --store F; sudo jetson_clocks
# and afterwards: sudo jetson_clocks --restore F
```
