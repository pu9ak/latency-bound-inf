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
- **DRAM does not explain the result.** `flash_attn_tile` uses about a tenth of peak DRAM
  throughput in every condition (% of peak sustained, SoC samples inside the kernel's launches,
  all 4 frames used):

  | `flash_attn_tile` 4096 x 256 | GPU DRAM read | GPU DRAM write | samples | whose traffic |
  |---|---:|---:|---:|---|
  | tenant 0 alone on 6 SMs (MPS, neighbours idle) | queued | queued | — | tenant 0 only (device-wide, nothing else runs) |
  | tenant 0 alone on 20 SMs (B, inside its own time slices) | 9.71 | 9.25 | 140,233 | tenant 0 only |
  | A: three tenants on 6 SMs each, at the same time | 8.86 | 7.29 | 442,813 | all three tenants (device-wide) |
  | B: three tenants time-slicing | 10.21 | 9.45 | 402,764 | whichever tenant holds the GPU (device-wide) |

  Per frame: [`command-output/flash-attn-by-frame.csv`](command-output/flash-attn-by-frame.csv).
  Device-wide traffic in A changes from 6.6 to 11.2 (read) between frames, because it includes
  the neighbours. Tenant 0's own traffic in B stays between 9.0 and 10.4.

  The first two rows compare tenant 0's own traffic on 6 and on 20 SMs. The last two compare the whole
  device in the two modes. No L2 hit rate was measured: Nsight Compute was not run.

## The captures and their links

| | capture | sharing | verified SMs | collected | raw files |
|---|---|---|---|---|---|
| A | [`20261217-010105-fg-6sm-busy`](captures/20261217-010105-fg-6sm-busy/) | MPS [6, 6, 6], busy neighbours | 6 of 20 (MPS `lspart`; nsys agrees) | CUDA trace, GPU time slices | in the folder |
| B | [`20261217-010301-fg-timeslice-busy`](captures/20261217-010301-fg-timeslice-busy/) | time-slicing, busy neighbours | whole GPU, 20 | same | in the folder |
| A, DRAM | [`20261218-145336-fg-6sm-busy-soc2`](captures/20261218-145336-fg-6sm-busy-soc2/) | MPS [6, 6, 6], busy neighbours | 6 of 20 | same + SoC DRAM (root) | on the Thor; SHA-256 in `raw-files.sha256` |
| B, DRAM | [`20261218-151118-fg-timeslice-busy-soc2`](captures/20261218-151118-fg-timeslice-busy-soc2/) | time-slicing, busy neighbours | whole GPU, 20 | same + SoC DRAM (root) | on the Thor; SHA-256 in `raw-files.sha256` |
| A, idle, DRAM | queued: waits for a quiet GPU | MPS [6, 6, 6], idle neighbours | 6 of 20 | same + SoC DRAM (root) | on the Thor; SHA-256 in `raw-files.sha256` |

The DRAM captures' raw files are under `/data/projects/rohan/profiles/<capture>/` on the Thor. Each
`profile.sqlite` is about 0.9 GB (about 25 million SoC samples), too large for git.

Open the static report from a checkout ([`report/index.html`](report/index.html), no server needed):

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
- **Device:** 120W power mode, GPU power-gating mask 512, 20 SMs (MPS `gpu_sms`). The clock was not
  pinned; it was 1386 MHz before and after each capture (`gpu_clock_mhz_before/after`).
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

## Caveats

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
uv run python visualizer/scripts/kernel_by_frame.py --kernel 'flash_attn_tile|4096|256' \
    $C/$A $C/$B $C/$SA $C/$SB > $R/command-output/flash-attn-by-frame.csv
uv run --with playwright python visualizer/scripts/browser_check.py $R/report $SA $SB \
    --kernel 'flash_attn_tile|4096|256' --frame 1 --out $R/browser-check-soc
```

Capture again on the Thor with the GPU quiet (about 2 minutes each; about 4 with SoC metrics):

```bash
uv run python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-busy \
    --name fg-6sm-busy --frames 5 --period 10 --deadline 4.5 --cuda-trace software
# with DRAM (root); cells fg-n3-6sm-busy, fg-n3-timeslice-busy, fg-n3-6sm-idle
sudo .venv/bin/python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-idle \
    --name fg-6sm-idle-soc2 --frames 5 --period 10 --deadline 4.5 --cuda-trace software \
    --soc-metrics --soc-settle 30
```
