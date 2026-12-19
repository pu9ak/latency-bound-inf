# Memory first look from saved Frameglass captures (#19, 2026-12-18)

**Question (#19, predictions E2, E3, E8):** What do the Frameglass captures of tenant 0 (Gemma 3 4B,
one 301-token image prompt per frame, 20-SM boot) already say about memory, before any Nsight Compute
run or memory-speed microbenchmark?

**Answer.** Numbers come from [`command-output/memory.txt`](command-output/memory.txt). Four captures,
5 traced frames each, all from [the GPU sharing comparison](../2026-12-17-frameglass-gpu-sharing/):
two on a 6-SM MPS partition and two time-sliced on all 20 SMs, both with two busy neighbours.

| ID | Prediction | Observation | Verdict |
|---|---|---|---|
| E8 | Pinning and unpinning the host buffer takes 1 to 2 ms, a small part of the time outside the GPU. | `cudaHostRegister` takes **3.09 to 3.21 ms** per frame (20 frames, 4 captures); `cudaHostUnregister` takes 0.04 to 0.07 ms. The pin falls inside the frame's GPU span, about 4.2 to 4.3 s after the first kernel. Against all of the frame's time without a tenant-0 kernel (before the first kernel and after the last: 137 to 151 ms on MPS, 182 to 210 ms time-sliced; plus idle gaps inside the span: 19 to 23 ms and 167 to 228 ms) it is about 2% on MPS and about 1% time-sliced. **No kernel runs during the pin.** It sits in a GPU gap of 7.5 to 8.4 ms on the MPS partition, about 35 to 40% of the 19 to 23 ms the GPU is idle inside a frame. Time-sliced, the same gap is 48 to 56 ms: tenant 0 gives up its turns while the CPU pins. | Small part: yes. 1 to 2 ms: no, about 3.1 ms. |
| E3 | Under time-slicing, the first kernels after a switch back to tenant 0 run slower; the extra time is less than 5% of the frame. | Launches that start in the first 100 us of one of tenant 0's own GPU turns against later launches of the same kernel. The slower-early kernel changes between the two captures: `mul_mat_q` 20 x 256 is 1.46x slower early in the first capture and 1.04x in the second; `k_bin_bcast` 20480 x 128 is 1.38x slower early only in the second. `mul_mat_vec_q` 1024 x 128 is *faster* early in both (0.55x, 0.58x). Summed over all groups, the extra time is 0.25 and 0.98 ms over the 4 used frames (0.06 and 0.24 ms per frame), under 0.01% of a ~4.5 s frame. | Under 5%: yes. A switch-back slowdown: not shown; it does not repeat. |
| E2 | The language model and the copy or convert kernels wait more for memory than the encoder kernels. | Only DRAM traffic was measured (SoC DRAM throughput, % of peak), not memory stalls or L2. Inside tenant 0's own time slices on 20 SMs: copy / convert 12.0 read, 11.5 write; elementwise 11.0, 11.2; attention 9.7, 9.3; matmul 9.0, 10.1. Every family uses about a tenth of peak. On the MPS partition the numbers are device-wide and include both neighbours, so they do not separate families. | Not answered. Copy and elementwise move slightly more DRAM bytes per ms, but kernel families do not split encoder from language model, and no stall data exists. |

**Not yet measured:**

- **E4** (busy MPS neighbours lower L2 hit rate): needs the idle-neighbour capture `fg-n3-6sm-idle`
  (queued, waiting for a quiet GPU) for kernel time and DRAM, and Nsight Compute for L2 and stalls.
- **E7** (llama.cpp uses only part of the compute buffer it reserves): needs one frame through a
  llama.cpp build that logs its allocation plan. The build is ready
  (`/data/projects/rohan/src/llama.cpp-allocdebug`, see its `ALLOCDEBUG.md`); the run is queued with
  the capture above. A first run on 2026-12-18 gave no plan: the copy logged at debug level, and
  llama-server dropped every debug line. Its log is in [`e7-first-run/`](e7-first-run/)
  (reserved compute buffers at lines 189–192 and 225–227 of `server.log`). The copy now logs at
  info level.
- **E1, E5, E6** and the Step 1 memory speeds need new runs.

## Method and limits

- **E8:** `cudaHostRegister` and `cudaHostUnregister` rows from each capture's `profile.sqlite`
  (CUDA runtime trace). "GPU gap" is the last kernel end before the pin to the first kernel start
  after it, over all kernels in the trace. "Outside GPU" in `memory.txt` is client latency minus
  the GPU span (first kernel start to last kernel end); "idle in frame" is the time inside the span
  with no tenant-0 kernel running.
- **E3:** a launch counts only when it starts and ends inside one tenant-0 GPU turn (context-switch
  trace). Groups need at least 20 early launches. Which launches land early is not random: kernels at
  the start of a graph segment land early more often. So a difference is an observation, not a cause.
  Kernel times come from the software CUDA trace.
- **E2:** SoC GPU DRAM read and write samples (about every 29 us) inside each family's launches,
  weighted by sample. Only the DRAM captures have SoC samples. First frame left out.
- All four captures share the clock setting of the comparison (120 W mode, clock not pinned).

## Reproduce

Code: `visualizer/memory.py` at commit `eea93c9` (unchanged since). E8 reads `profile.sqlite`, which
is in the folder for the first two captures and on the Thor for the DRAM pair (SHA-256 in each
capture's `raw-files.sha256`).

```bash
C=results/2026-12-17-frameglass-gpu-sharing/captures
uv run python -m visualizer.memory $C/20261217-010105-fg-6sm-busy $C/20261217-010301-fg-timeslice-busy \
  /data/projects/rohan/profiles/20261218-145336-fg-6sm-busy-soc2 \
  /data/projects/rohan/profiles/20261218-151118-fg-timeslice-busy-soc2
```
