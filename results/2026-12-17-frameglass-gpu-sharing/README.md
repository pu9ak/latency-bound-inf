# Frameglass GPU sharing comparison: 6-SM MPS partition vs. three-way time-slicing (#17, #14 step 8, 2026-12-17)

**Question (#17, GPU sharing comparison demo; #14 trace check):** With three busy tenants on the 20-SM
boot, where does tenant 0's frame time go on its own 6-SM MPS partition, and where does it go when
the three tenants time-slice the whole GPU?

**Answer (one capture each, 5 traced frames, the first left out; numbers from
[`command-output/compare.txt`](command-output/compare.txt)):**

- **Frame time is the same within 1%:** median 4528.7 ms on the 6-SM partition (A) and 4564.9 ms
  time-sliced (B), +36.2 ms. This repeats the pilot (about 4.4 s and 4.5 s on 20 SMs, #14).
  At D = 4.5 s from request send, A misses 3 of 4 frames and B misses 4 of 4. Every frame was
  answered. Both medians are within 65 ms of D, so D = 4.5 s sits on the edge for both.
- **The time goes to different places.** In B the two neighbours hold the GPU for 2751.5 ms of
  tenant 0's 4357.1 ms GPU span (union of their time slices, nsys `--gpuctxsw`), in 713 slices of
  tenant 0 per frame. In A tenant 0 has its own SMs and is never switched out.
- **Kernel times under time-slicing include the neighbours' slices.** B's busy time (union of tenant
  0's kernel intervals, 4129.8 ms) overlaps the 2751.5 ms the neighbours held the GPU. A kernel in
  flight when tenant 0's context is saved keeps its interval open. So B's per-kernel times are not
  compute times: `flash_attn_tile` (4096 x 256, 27 launches per frame) is 331.1 ms per frame
  *shorter* in B (2873.5 vs 3204.6 ms), where it has all 20 SMs while it runs, yet the frame is not
  faster. Idle gaps inside the span grow from 19.6 to 219.2 ms, and the copy / convert family grows
  by 82.8 ms.
- **Memory:** no L2 or DRAM comparison is possible from these captures. On the Thor, nsys GPU
  metrics, nsys SoC metrics and Nsight Compute all refuse an unprivileged user (`ERR_NVGPUCTRPERM`);
  sudo needs a password in this session. The viewer shows L2 and DRAM as unknown, with that reason.
  The one memory fact recorded is the same in both: 77.4 MB of CUDA memory copies per frame
  (tenant 0 process scope).

## The two captures and their links

| | capture | sharing | verified SMs | CUDA trace | neighbours |
|---|---|---|---|---|---|
| A | [`20261217-010105-fg-6sm-busy`](captures/20261217-010105-fg-6sm-busy/) | MPS partitions [6, 6, 6] | 6 of 20 (MPS `lspart`; nsys inside the partition agrees) | software | 2, saturating |
| B | [`20261217-010301-fg-timeslice-busy`](captures/20261217-010301-fg-timeslice-busy/) | time-slicing | whole GPU, 20 | software | 2, saturating |

Open the static report from a checkout ([`report/index.html`](report/index.html), no server needed):

- Comparison, `flash_attn_tile` selected:
  `report/index.html#compare=20261217-010105-fg-6sm-busy,20261217-010301-fg-timeslice-busy&kernel=flash_attn_tile|4096|256`
- A alone: `report/index.html#20261217-010105-fg-6sm-busy&frame=1`
- B alone: `report/index.html#20261217-010301-fg-timeslice-busy&frame=1`

[`report/sources.json`](report/sources.json) gives the SHA-256 of each capture's raw files.
[`browser-check/`](browser-check/) is a headless Chromium check of the report against its data
(13 of 13 pass, no console errors): [`checks.json`](browser-check/checks.json),
[`compare.png`](browser-check/compare.png), [`single.png`](browser-check/single.png).

**Memory view example** (the comparison's selected kernel, `flash_attn_tile` at 4096 x 256):
L2 hit rate unknown in both (no Nsight Compute run: needs root); DRAM unknown in both (no GPU
metrics: needs root). See the kernel table in [`browser-check/compare.png`](browser-check/compare.png).

## Settings

- **Code:** captures ran from commit `1cd1b1c` on `frameglass` (`harness_commit` in each `meta.json`).
  The bundles here were rebuilt with the `bundle.py` of the commit that adds this folder (GPU slices by
  process); rebuilding from the raw files in this folder gives identical `bundle.json` files.
- **Config:** [`frameglass_demo_20sm.toml`](frameglass_demo_20sm.toml), cells `fg-n3-6sm-busy` and
  `fg-n3-timeslice-busy`.
- **Device:** 120W power mode, GPU power-gating mask 512, 20 SMs (MPS `gpu_sms` in A). Clock not
  pinned (sudo needs a password); 1386 MHz before and after each capture (`gpu_clock_mhz_before/after`).
- **Tenant 0:** Gemma 3 4B QAT Q4_0, host llama-server `/data/projects/rohan/src/llama.cpp` (the
  build of S4 rep1, not the faster `9d7b2d7` of `2026-12-10-build-ab-20sm`), under `nsys launch` with
  `--trace=cuda-sw,nvtx --cuda-graph-trace=node`, and `--gpuctxsw=true` at `nsys start`.
  One tile (`00000`), one-token answer, 3 warm-up frames, then 5 frames every 10 s.
- **Neighbours:** tenants 1 and 2 in containers (`lbi-llama-server:v1`), each with a request running
  for the whole capture (14 requests each in A, 19 each in B; `background-*.jsonl`).
- **Time origin and D:** frame time is client send to last token (`frames.jsonl`). D = 4.5 s from
  request send. There is no mailbox in a capture, so send is arrival.
- **Other GPU jobs:** the capture preflight passed (peak 1% in A, 2% in B over 20 s,
  `meta.json` → `preflight`). A labmate ran short GPU jobs during the session; the preflight cannot see
  a job that starts after it.

## Caveats

- One capture per condition and four frames each: no repeat, so no spread across repeats. These are
  trace evidence for #14, not a replacement for its 60-frame cells.
- Under MPS, the clients share the MPS server's context, so the GPU time-slice lanes do not show
  exclusive use there. In A, frame 1 shows a neighbour context resident through the frame.
- Frames are matched to client requests by order (an inferred match), as in every bundle.
- The stream labels ("vision encoder", "language model") come from a rule (the stream that runs
  `im2col`), not from the model.

## Rebuild

```bash
R=results/2026-12-17-frameglass-gpu-sharing
uv run python -m visualizer.bundle $R/captures/20261217-010105-fg-6sm-busy
uv run python -m visualizer.bundle $R/captures/20261217-010301-fg-timeslice-busy
uv run python -m visualizer.compare $R/captures/20261217-010105-fg-6sm-busy \
    $R/captures/20261217-010301-fg-timeslice-busy --top 25 > $R/command-output/compare.txt
uv run python -m visualizer.export --out $R/report $R/captures/*
uv run --with playwright python visualizer/scripts/browser_check.py $R/report \
    20261217-010105-fg-6sm-busy 20261217-010301-fg-timeslice-busy \
    --kernel 'flash_attn_tile|4096|256' --out $R/browser-check
```

Capture again (on the Thor, GPU quiet, about 2 minutes each):

```bash
uv run python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-6sm-busy \
    --name fg-6sm-busy --frames 5 --period 10 --deadline 4.5 --cuda-trace software
uv run python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n3-timeslice-busy \
    --name fg-timeslice-busy --frames 5 --period 10 --deadline 4.5 --cuda-trace software
```
