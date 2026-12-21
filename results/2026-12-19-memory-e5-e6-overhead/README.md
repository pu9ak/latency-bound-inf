# Memory with more tenants, a CPU memory job, profiling overhead, and memory tracking (#19 E5, E6, Tier 1; #43 step 3)

**Questions (#19):** E5: does each tenant hold its own weights, and does DRAM traffic grow with
the number of tenants? E6: does a CPU job that uses memory bandwidth slow the kernels that wait
for memory? Tier 1: what does each profiling source cost in frame time (#43 step 3: SoC
sampling)? Checks: CUDA memory events against nvidia-smi; the PyTorch adapter on SmolVLA.

All captures: tenant 0 (Gemma 3 4B, one tile) on the whole GPU (20 SMs), clocks pinned with
`jetson_clocks` (GPU 1,386 MHz, memory 4,266 MHz), restored and checked after each block.
No other process held the GPU during the frames used here: the first E5 captures (06:07–06:13)
shared it with Codex's server and were run again (`-b`, 07:02–07:08).

## Answers

In plain words: every tenant keeps its own 7 GB copy of the model, and five of them fit easily.
When tenants take turns on the GPU, each turn starts by reading its data from DRAM again,
because the other tenants' turns pushed it out of the L2: tenant 0's attention kernel reads
4.1 times as much from DRAM for the same work, and takes 5% longer. A CPU job that streams
memory slows the frame by 6%, and it is the kernels that wait for memory that slow down; the
big attention kernel does not. Profiling with nsys costs 0.3% of the frame, and sampling DRAM
or tracking CUDA memory on top of it costs nothing measurable.

| | Observation | Evidence |
|---|---|---|
| **E5** each tenant holds its own weights; DRAM traffic grows with tenants; weights fit | Yes, yes (1 → 3), yes. GPU memory: 1 tenant 7,162 MiB, 3 tenants 21,462 MiB, 5 tenants 35,762 MiB (7,150–7,162 MiB each, of 122 GB). GPU DRAM read, whole chip, frames 2–4: 2.13%, 8.16%, 8.41% of peak. Frame 1,420.7, 4,340.1, 7,239.3 ms (time-sliced turns). | [`tenants-memory.txt`](command-output/tenants-memory.txt) |
| **Why DRAM traffic jumps from 1 to 3 tenants** (only one runs at a time) | `flash_attn_tile`, inside tenant 0's own GPU time slices: DRAM read 2.25% alone, 9.21% with two busy neighbours (4.1×), for the same work; time on the GPU 956.3 → 1,004.6 ms per frame (+5%). The neighbours' turns evict tenant 0's data from the L2 (it holds about 32 MiB: [cache history](../2026-12-19-cache-history/README.md)). | [`flash-attn-dram-frames-2-4.txt`](command-output/flash-attn-dram-frames-2-4.txt), [`flash-attn-by-frame.csv`](command-output/flash-attn-by-frame.csv) |
| **E6** a CPU memory job slows the kernels that wait for memory | Yes. The job (4 threads of memcpy) moved 128.6 GB/s (CPU DRAM read 23.45% of peak). Frame 1,420.7 → 1,505.8 ms (+6.0%). Element-wise and copy kernels +42% to +62% (`convert_unary_cont_vec4` 21.8 → 35.3 ms per frame), `flash_attn_tile` +0.1%. Slowdown against memory stall share (Nsight Compute, alone, 2 repeats): Spearman +0.72, 10 groups. Exception: `k_bin_bcast` 20480×128, 60% stalls, +1.7%. | [`compare-e6.txt`](command-output/compare-e6.txt), [`e6-slowdown-vs-stalls.txt`](command-output/e6-slowdown-vs-stalls.txt) |
| **Tier 1 / #43 step 3** profiling overhead | Against unprofiled frames (mean of run medians 1,417.2 ms; runs 1,416.0–1,418.4): nsys +4.4 ms (+0.31%), nsys + SoC metrics +4.3 ms (+0.30%), nsys + CUDA memory usage +4.1 ms (+0.29%). Two independent runs each, in the order A B C D D C B A: a range, not an interval. SoC sampling and memory tracking add nothing beyond nsys's own cost. | [`overhead.txt`](command-output/overhead.txt) |
| **Check:** CUDA memory events against nvidia-smi | Device memory held from the events, 7,023.9 MiB, against nvidia-smi's 7,162 MiB for the process: 138.1 MiB (1.9%) less, the CUDA context and code. Pinned host memory (1,430.5 MiB) is separate. The events start with the process under `nsys launch`, so levels are absolute. | [`cuda-memory-check.txt`](command-output/cuda-memory-check.txt) |
| **Check:** PyTorch adapter (SmolVLA) | Works: 13,518 allocations per frame, all freed, the same in each of 5 frames; activations peak at 33.2 MiB. Allocation sites from Python frames (Llama RMS norm, SmolVLA `apply_rope`). Recording slows frames (345–426 ms against about 285 ms): a diagnostic mode. | [`captures/20261219-070125-smolvla-memhist/`](captures/20261219-070125-smolvla-memhist/) |

## In the viewer

The static report [`report/index.html`](report/index.html) (opens from a checkout, no server)
holds the captures behind both explanations, each checked in headless Chromium (13 of 13 checks):

- **Time-slicing evicts tenant 0's data** (`flash_attn_tile`, alone against 3 tenants):
  `report/index.html#compare=20261219-070221-e5-n1-pinned-b,20261219-070521-e5-n3-pinned-b&kernel=flash_attn_tile|4096|256&frame=2`.
  The kernel row gives "of which tenant 0 held the GPU" (956.3 against 1,004.6 ms) and the DRAM
  read inside tenant 0's own slices; the page averages frames 1–4 (1.5% against 8.8%), the table
  above uses frames 2–4. [`browser-check-timeslice/`](browser-check-timeslice/)
- **The governor, not memory, slowed `mul_mat_vec_q`** (idle against busy MPS neighbours):
  `report/index.html#compare=20261219-002427-fg-6sm-idle-podgov,20261218-145336-fg-6sm-busy-soc2&kernel=mul_mat_vec_q|10240|128&frame=2`.
  The "GPU clock at launch" row: 54 of 136 launches below 1,386 MHz (lowest 315 MHz) in the
  idle capture; the clock lane shows the step about 50 ms into the frame, where these launches
  run. With pinned clocks the two agree (22.1 against 23.8 ms per frame,
  [compare-idle-pinned-vs-busy](../2026-12-17-frameglass-gpu-sharing/command-output/compare-idle-pinned-vs-busy.txt)).
  [`browser-check-clock/`](browser-check-clock/)

## Captures

| capture | what |
|---|---|
| `20261219-070221-e5-n1-pinned-b` | 1 tenant (E5 baseline, E6 baseline) |
| `20261219-070521-e5-n3-pinned-b` | 3 tenants, time-sliced, 2 busy neighbours |
| `20261219-061358-e5-n5-pinned` | 5 tenants, time-sliced, 4 busy neighbours |
| `20261219-061754-e6-hog-pinned` | 1 tenant + CPU memory job |
| `oh-B-r1`, `oh-B-r2` / `oh-C-*` / `oh-D-*` | nsys / + SoC metrics / + CUDA memory usage, 10 frames each |
| [`unprofiled/`](unprofiled/) | the harness controller, 20 frames, no profiler (cell `fg-n1-alone-unprofiled`, config [`frameglass_demo_20sm_shared.toml`](frameglass_demo_20sm_shared.toml): the repo config with the GPU-load limit at 100%) |
| `20261219-070125-smolvla-memhist` | SmolVLA under `--memory-history`; `memory_events.csv.gz` (#19 format) |

Each capture folder has `frames.jsonl`, `meta.json` (device, clocks, `gpu_apps`), `gpu_clock.csv`,
server logs and `raw-files.sha256`. `profile.sqlite`, `profile.nsys-rep` and the SmolVLA snapshot
stay on the Thor (`RAW.txt`).

## Caveats

- One capture per condition (E5, E6), 4 frames used; two runs per overhead mode.
- E5 used time-slicing; with MPS partitions the 3-tenant DRAM traffic is in
  [2026-12-17-frameglass-gpu-sharing](../2026-12-17-frameglass-gpu-sharing/README.md).
- DRAM throughput is "% of peak" as the SoC reports it; frames 0 and 1 are left out (the SoC
  counter delay, same folder).
- The CPU memory job also uses 4 of 14 CPU cores; llama-server's CPU work in a frame is small,
  but CPU contention is not separated from memory contention.

## Rebuild

```bash
R=results/2026-12-19-memory-e5-e6-overhead; P=/data/projects/rohan/profiles  # raw files on the Thor
N1=$P/20261219-070221-e5-n1-pinned-b; N3=$P/20261219-070521-e5-n3-pinned-b
N5=$P/20261219-061358-e5-n5-pinned; E6=$P/20261219-061754-e6-hog-pinned
uv run python visualizer/scripts/tenants_memory.py $N1 $N3 $N5 $E6 > $R/command-output/tenants-memory.txt
uv run python -m visualizer.compare $N1 $E6 --top 15 > $R/command-output/compare-e6.txt
uv run python visualizer/scripts/slowdown_vs_stalls.py $N1 $E6 results/2026-12-19-memory-ncu/ncu-groups.csv \
    > $R/command-output/e6-slowdown-vs-stalls.txt
uv run python visualizer/scripts/kernel_by_frame.py --kernel 'flash_attn_tile|4096|256' $N1 $N3 \
    > $R/command-output/flash-attn-by-frame.csv
uv run python visualizer/scripts/dram_by_frames.py $R/command-output/flash-attn-by-frame.csv --frames 2,3,4 \
    > $R/command-output/flash-attn-dram-frames-2-4.txt
uv run python visualizer/scripts/overhead.py --unprofiled $R/unprofiled/*/ --captures $P/*-oh-[BCD]-r[12] \
    > $R/command-output/overhead.txt
uv run python visualizer/scripts/cuda_memory_check.py $P/*-oh-D-r[12] > $R/command-output/cuda-memory-check.txt
```
