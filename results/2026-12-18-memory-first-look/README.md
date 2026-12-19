# Memory first look from saved Frameglass captures (#19, 2026-12-18)

**Question (#19, predictions E2, E3, E7, E8):** What do the Frameglass captures of tenant 0 (Gemma 3 4B,
one 301-token image prompt per frame, 20-SM boot) already say about memory, before any Nsight Compute
run or memory-speed microbenchmark?

**Answer.** Numbers come from [`command-output/memory.txt`](command-output/memory.txt). Four captures,
5 traced frames each, all from [the GPU sharing comparison](../2026-12-17-frameglass-gpu-sharing/):
two on a 6-SM MPS partition and two time-sliced on all 20 SMs, both with two busy neighbours.

| ID | Prediction | Observation | Verdict |
|---|---|---|---|
| E8 | Pinning and unpinning the host buffer takes 1 to 2 ms, a small part of the time outside the GPU. | `cudaHostRegister` takes **3.09 to 3.21 ms** per frame (20 frames, 4 captures); `cudaHostUnregister` takes 0.04 to 0.07 ms. The pin falls inside the frame's GPU span, about 4.2 to 4.3 s after the first kernel. Against all of the frame's time without a tenant-0 kernel (before the first kernel and after the last: 137 to 151 ms on MPS, 182 to 210 ms time-sliced; plus idle gaps inside the span: 19 to 23 ms and 167 to 228 ms) it is about 2% on MPS and about 1% time-sliced. **No kernel runs during the pin.** It sits in a GPU gap of 7.5 to 8.4 ms on the MPS partition, about 35 to 40% of the 19 to 23 ms the GPU is idle inside a frame. Time-sliced, the same gap is 48 to 56 ms: tenant 0 gives up its turns while the CPU pins. | Small part: yes. 1 to 2 ms: no, about 3.1 ms. |
| E3 | Under time-slicing, the first kernels after a switch back to tenant 0 run slower; the extra time is less than 5% of the frame. | Launches that start in the first 100 us of one of tenant 0's own GPU turns against later launches of the same kernel. The slower-early kernel changes between the two captures: `mul_mat_q` 20 x 256 is 1.46x slower early in the first capture and 1.04x in the second; `k_bin_bcast` 20480 x 128 is 1.38x slower early only in the second. `mul_mat_vec_q` 1024 x 128 is *faster* early in both (0.55x, 0.58x). Summed over all groups, the extra time is 0.25 and 0.98 ms over the 4 used frames (0.06 and 0.24 ms per frame), under 0.01% of a ~4.5 s frame. | Under 5%: yes. A switch-back slowdown: not shown; it does not repeat. |
| E7 | For a 301-token prompt, llama.cpp uses only part of the memory it reserves for computation. | llama.cpp reserves its compute buffers once, for the worst case: a 512-token batch that attends over the whole 131,072-token context. Language model: **209.52 MiB GPU + 149.53 MiB host reserved**. The largest graph of a real frame (the 256 image tokens) needs **40.51 MiB GPU (19%) and 10.51 MiB host (7%)**; the other four graphs of the frame need 0.16 to 5.70 MiB. The gap is mostly the attention mask: 128 MiB in the worst-case plan, held twice (host and GPU copy), sized by the context length. In a real frame the attention covers only the ~300 tokens in the cache. Vision encoder: **121.25 MiB GPU + 9.19 MiB CPU reserved, and every image needs all of it** (each image is 896 x 896, the same as the worst case). | Yes for the language model (at most 19% of the GPU buffer, 7% of the host buffer). No for the vision encoder (100%). |
| E2 | The language model and the copy or convert kernels wait more for memory than the encoder kernels. | Only DRAM traffic was measured (SoC DRAM throughput, % of peak), not memory stalls or L2. Inside tenant 0's own time slices on 20 SMs: copy / convert 12.0 read, 11.5 write; elementwise 11.0, 11.2; attention 9.7, 9.3; matmul 9.0, 10.1. Every family uses about a tenth of peak. On the MPS partition the numbers are device-wide and include both neighbours, so they do not separate families. | Not answered. Copy and elementwise move slightly more DRAM bytes per ms, but kernel families do not split encoder from language model, and no stall data exists. |

**E4, first data (2026-12-19):**

| E4 | Under MPS, busy neighbours lower the L2 hit rate. Kernels that wait more for memory slow down more. | Tenant 0 on its 6-SM partition, neighbours idle (`fg-6sm-idle-podgov`, default governor) against busy (`fg-6sm-busy-soc2`), median of frames 1–4, from [`compare-idle-podgov-vs-busy.txt`](../2026-12-17-frameglass-gpu-sharing/command-output/compare-idle-podgov-vs-busy.txt). Busy neighbours add 48.4 ms to the frame (4,461.4 → 4,509.9 ms, 1.1%). The small memory-heavy families slow most: normalization +15.4 ms (+13%), elementwise +18.6 ms (+7%), copy / convert +11.7 ms (+7%). Attention +19.0 ms (+0.6%); matmul −16.7 ms (−3%). | Second half: the direction matches (memory-heavy families slow more). First half (L2 hit rate): not measured; needs Nsight Compute. One capture per side, 4 frames: no repeat. |

With the neighbours idle, the default governor holds the GPU clock at 315 MHz for the first
141–163 ms of each frame (`gpu_clock.csv`); a capture with pinned clocks
(`fg-6sm-idle-pinned`) is 131 ms faster per frame. So "idle against busy" with the default
governor mixes the neighbours' memory traffic with the clock ramp at the start of the frame.
The pinned capture is in [`compare-idle-pinned-vs-busy.txt`](../2026-12-17-frameglass-gpu-sharing/command-output/compare-idle-pinned-vs-busy.txt)
(clocks differ between its two sides).

**Step 1** (the Thor's memory speeds) is in
[`2026-12-19-thor-memory-speeds`](../2026-12-19-thor-memory-speeds/).

**Not yet measured:** E1, E5, E6 need new runs; L2 hit rate and memory stalls (E1–E4) need Nsight
Compute (root).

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
- **E7:** one llama-server run with a copy of llama.cpp that logs every compute-buffer allocation ([`ggml-alloc-allocdebug.patch`](ggml-alloc-allocdebug.patch), a diff against `/data/projects/rohan/src/llama.cpp/ggml/src/ggml-alloc.c`). With `GGML_ALLOC_REPLAN=1` the copy plans every graph again, so each graph of a frame gets its own plan and peak. In normal use llama.cpp plans once and keeps the reserved buffers. One warm-up frame, then one measured frame (`task 5`), same tile and prompt as the captures. The GPU was busy (zhenkun's job), so the run's timing is not valid; the plan does not depend on timing. Plans: [`command-output/e7-plans.txt`](command-output/e7-plans.txt) (plans 11 to 16 are the measured frame); plan lines from the log: [`e7-replan-run/plan-lines.txt`](e7-replan-run/plan-lines.txt); the full 8 MB log stays on the Thor (`/data/projects/rohan/runs/ggml-alloc-trace/20261218-205424-replan/`, SHA-256 in `e7-replan-run/raw-files.sha256`). The first run, without re-planning, is in [`e7-first-run/`](e7-first-run/).
- All four captures share the clock setting of the comparison (120 W mode, clock not pinned).

## Reproduce

Code: `visualizer/memory.py` at commit `eea93c9` (unchanged since). E8 reads `profile.sqlite`, which
is in the folder for the first two captures and on the Thor for the DRAM pair (SHA-256 in each
capture's `raw-files.sha256`).

```bash
# E7 (one frame through the allocdebug copy, then the plans)
GGML_ALLOC_REPLAN=1 uv run python visualizer/scripts/ggml_alloc_trace.py configs/frameglass_demo_20sm.toml \
  --server-bin /data/projects/rohan/src/llama.cpp-allocdebug/build/bin/llama-server --out RUN_DIR
uv run python visualizer/scripts/ggml_plan.py RUN_DIR/server.log

C=results/2026-12-17-frameglass-gpu-sharing/captures
uv run python -m visualizer.memory $C/20261217-010105-fg-6sm-busy $C/20261217-010301-fg-timeslice-busy \
  /data/projects/rohan/profiles/20261218-145336-fg-6sm-busy-soc2 \
  /data/projects/rohan/profiles/20261218-151118-fg-timeslice-busy-soc2
```
