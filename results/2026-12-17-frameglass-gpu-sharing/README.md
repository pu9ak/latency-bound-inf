# Frameglass GPU sharing comparison: 6-SM MPS partition vs. three-way time-slicing (#17, #14 step 8, 2026-12-17)

**Question (#17, GPU sharing comparison demo; #14 trace check):** With three busy tenants on the 20-SM
boot, where does tenant 0's frame time go on its own 6-SM MPS partition (A), and where does it go
when the three tenants time-slice the whole GPU (B)? Does the DRAM traffic of the largest kernel differ?

**Answer (two pairs of captures, 5 traced frames each, the first left out). Numbers come from
[`command-output/compare.txt`](command-output/compare.txt) (timing pair) and
[`command-output/compare-soc.txt`](command-output/compare-soc.txt) (DRAM pair):**

- **Frame time is the same within run-to-run variation.** Median of the 4 frames used: A 4528.7 ms, B
  4564.9 ms (+36.2) in the timing pair; A 4693.5 ms, B 4589.9 ms (−103.6) in the DRAM pair. The sign
  flips between pairs, so these captures cannot order the two modes. This repeats the pilot
  (about 4.4 s and 4.5 s on 20 SMs, #14). At D = 4.5 s from request send, A misses 3 of 4 frames and
  B 4 of 4 in both pairs. Every frame was answered.
- **The time goes to different places.** In B the two neighbours hold the GPU for 2751.5 ms of tenant
  0's 4357.1 ms GPU span (union of their time slices, nsys `--gpuctxsw`), across 713 tenant-0 slices
  per frame. In A tenant 0 has its own 6 SMs and is never switched out.
- **Under time-slicing, kernel intervals include the neighbours' slices.** B's busy time (union of
  tenant 0's kernel intervals, 4129.8 ms) overlaps the 2751.5 ms the neighbours held the GPU. A kernel in
  flight when tenant 0's context is saved keeps its interval open. So B's per-kernel times are not
  compute times. `flash_attn_tile` (4096 x 256, 27 launches per frame) reads 331.1 ms per frame
  *shorter* in B (2873.5 vs 3204.6 ms), where it has all 20 SMs while it runs, yet the frame is not
  faster. Idle gaps inside the span grow from 19.6 to 219.2 ms, and copy / convert grows by 82.8 ms.
- **DRAM traffic of `flash_attn_tile` is low and about the same in both modes.** The values are % of peak
  sustained DRAM throughput, from SoC samples inside the kernel's launches, frames 2–4:

  | `flash_attn_tile` 4096 x 256 | GPU DRAM read | GPU DRAM write | samples | scope |
  |---|---:|---:|---:|---|
  | A, 6-SM MPS | 11.41 | 8.72 | 353,492 | device: all three tenants run at the same time |
  | B, time-sliced | 10.44 | 9.41 | 310,987 | device: whichever tenant holds the GPU |
  | B, inside tenant 0's own slices | 11.28 | 9.02 | 105,427 | tenant 0 alone on 20 SMs |

  The kernel uses about a tenth of DRAM bandwidth in every condition, so DRAM bandwidth does not explain
  the sharing result. This fits the near 1 / SMs scaling of S4 (#14).
  Tenant 0 alone on 20 SMs (11.28%) reads at about the rate of all three tenants together on 6 SMs
  each (11.41%). No L2 hit rate was measured: Nsight Compute was not run.

## The captures and their links

| | capture | sharing | verified SMs | collected | raw files |
|---|---|---|---|---|---|
| A | [`20261217-010105-fg-6sm-busy`](captures/20261217-010105-fg-6sm-busy/) | MPS [6, 6, 6] | 6 of 20 (MPS `lspart`; nsys agrees) | CUDA trace, GPU context switches | in the folder |
| B | [`20261217-010301-fg-timeslice-busy`](captures/20261217-010301-fg-timeslice-busy/) | time-slicing | whole GPU, 20 | same | in the folder |
| A, DRAM | [`20261217-012706-fg-6sm-busy-soc`](captures/20261217-012706-fg-6sm-busy-soc/) | MPS [6, 6, 6] | 6 of 20 | same + SoC metrics (root) | on the Thor; SHA-256 in `raw-files.sha256` |
| B, DRAM | [`20261217-012935-fg-timeslice-busy-soc`](captures/20261217-012935-fg-timeslice-busy-soc/) | time-slicing | whole GPU, 20 | same + SoC metrics (root) | on the Thor; SHA-256 in `raw-files.sha256` |

The DRAM pair's raw files are under `/data/projects/rohan/profiles/<capture>/` on the Thor. Each
`profile.sqlite` is about 0.9 GB (25 million SoC samples), too large for git.

Open the static report from a checkout ([`report/index.html`](report/index.html), no server needed):

- Comparison (timing pair), `flash_attn_tile` selected:
  `report/index.html#compare=20261217-010105-fg-6sm-busy,20261217-010301-fg-timeslice-busy&kernel=flash_attn_tile|4096|256&frame=1`
- **Memory view example** (DRAM pair, `flash_attn_tile` selected, frame 2 with the DRAM lane):
  `report/index.html#compare=20261217-012706-fg-6sm-busy-soc,20261217-012935-fg-timeslice-busy-soc&kernel=flash_attn_tile|4096|256&frame=2`
- One capture: `report/index.html#20261217-010105-fg-6sm-busy&frame=1`, and likewise for the others.

[`report/sources.json`](report/sources.json) gives the SHA-256 of every capture's files, including
the raw files kept on the Thor. Headless Chromium checks of the report against its own data both pass
13 of 13, with no console errors: [`browser-check/`](browser-check/) for the timing pair and
[`browser-check-soc/`](browser-check-soc/) for the DRAM pair. Each folder has `checks.json`,
`compare.png` and `single.png`.

## Settings

- **Code:** all four captures ran with `capture.py` from `frameglass` (`harness_commit` `1cd1b1c` in
  the timing pair). The DRAM pair also used the uncommitted `--soc-metrics` and `--run-as=root`
  changes, which are committed with this folder. All bundles here were rebuilt with the `bundle.py`
  of the commit that adds this folder.
- **Config:** [`frameglass_demo_20sm.toml`](frameglass_demo_20sm.toml), cells `fg-n3-6sm-busy` and
  `fg-n3-timeslice-busy`.
- **Device:** 120W power mode, GPU power-gating mask 512, 20 SMs (MPS `gpu_sms`). The clock was not
  pinned. It was 1386 MHz before and after each capture (`gpu_clock_mhz_before/after`).
- **Tenant 0:** Gemma 3 4B QAT Q4_0 on the host llama-server `/data/projects/rohan/src/llama.cpp`. This
  is the build of S4 rep1, not the faster `9d7b2d7` of `2026-12-10-build-ab-20sm`. It runs under
  `nsys launch --trace=cuda-sw,nvtx --cuda-graph-trace=node`, with `--gpuctxsw=true` at `nsys start`.
  The DRAM pair adds `--soc-metrics=true --soc-metrics-set=t264` and runs as root under sudo. Each
  capture sends one tile (`00000`) with a one-token answer: 3 warm-up frames, then 5 frames every 10 s.
- **Neighbours:** tenants 1 and 2 run in containers (`lbi-llama-server:v1`). Each keeps a request running
  for the whole capture. The requests per neighbour were 14 (A), 19 (B), 18 (A, DRAM) and 25
  (B, DRAM), all without errors (`background-*.jsonl`).
- **Time origin and D:** frame time is client send to last token (`frames.jsonl`). D = 4.5 s from
  request send. A capture has no mailbox, so send is arrival.
- **Other GPU jobs:** the capture preflight passed for all four, with a peak of 1–3% over 20 s
  (`meta.json` → `preflight`). A labmate ran short GPU jobs during the session. The preflight cannot see
  a job that starts after it.

## How the memory measurement was found

- An unprivileged user gets none of nsys GPU metrics, nsys SoC metrics or Nsight Compute on the Thor
  (`ERR_NVGPUCTRPERM`, `RmProfilingAdminOnly: 1`).
- Under sudo, nsys starts the traced program as the invoking user. Under MPS it then waits forever for
  the root MPS server, because MPS serves one user at a time. `capture.py` now passes `--run-as=root`
  when it runs as root.
- The Thor's GPU metric set (`--gpu-metrics`) has **no DRAM or L2 metric**: only clocks, copy engines,
  GR/SM/tensor activity and warps in flight. A diagnostic capture showed this:
  `/data/projects/rohan/profiles/20261217-011704-fg-timeslice-busy-gpumetrics/`, not used here.
- The SoC metric set `t264` has DRAM read and write throughput by source (GPU, CPU, all), measured at
  the memory controller. This folder uses it.

## Caveats

- One capture per condition per pair, 4 frames used each: there is no repeat inside a pair. These are
  trace evidence for #14, not a replacement for its 60-frame cells.
- **SoC sampling started about 19 s after the trace**, so frames 0 and 1 of the DRAM pair have no DRAM
  samples. The DRAM values cover frames 2–4. The viewer shows the coverage of each frame.
- The DRAM pair's frames are slower and more spread in A (4468.8 to 4850.6 ms against 4489.3 to
  4559.5 ms without SoC metrics). The SoC sampling (every 28.9 µs) can disturb the run. Its overhead was
  not measured. Use the timing pair for times and the DRAM pair for DRAM.
- GPU DRAM traffic is device scope. Under MPS it includes both busy neighbours. Only the time-sliced
  "own slices" row isolates tenant 0.
- Under MPS, the clients share the MPS server's context, so the time-slice lanes do not show exclusive
  use there. In A, neighbour contexts look resident through the frame.
- Frames are matched to client requests by order (an inferred match), as in every bundle.
- The stream labels ("vision encoder", "language model") come from a rule (the stream that runs
  `im2col`), not from the model.

## Rebuild

```bash
R=results/2026-12-17-frameglass-gpu-sharing; C=$R/captures
A=20261217-010105-fg-6sm-busy; B=20261217-010301-fg-timeslice-busy
SA=20261217-012706-fg-6sm-busy-soc; SB=20261217-012935-fg-timeslice-busy-soc
uv run python -m visualizer.bundle $C/$A          # the timing pair: raw files are in the folder
uv run python -m visualizer.bundle $C/$B
# the DRAM pair: rebuild where the raw files are, then copy bundle.json here
uv run python -m visualizer.bundle /data/projects/rohan/profiles/$SA
uv run python -m visualizer.bundle /data/projects/rohan/profiles/$SB
uv run python -m visualizer.compare $C/$A $C/$B --top 25 > $R/command-output/compare.txt
uv run python -m visualizer.compare $C/$SA $C/$SB --top 25 > $R/command-output/compare-soc.txt
uv run python -m visualizer.export --out $R/report $C/$A $C/$B $C/$SA $C/$SB
uv run --with playwright python visualizer/scripts/browser_check.py $R/report $SA $SB \
    --kernel 'flash_attn_tile|4096|256' --frame 2 --out $R/browser-check-soc
```

Capture again on the Thor with the GPU quiet. Each capture takes about 2 minutes:

```bash
uv run python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-busy \
    --name fg-6sm-busy --frames 5 --period 10 --deadline 4.5 --cuda-trace software
uv run python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-timeslice-busy \
    --name fg-timeslice-busy --frames 5 --period 10 --deadline 4.5 --cuda-trace software
# with DRAM (root): the same, run as root with --soc-metrics
sudo .venv/bin/python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-busy \
    --name fg-6sm-busy-soc --frames 5 --period 10 --deadline 4.5 --cuda-trace software --soc-metrics
```
