# ADR: address-trace replay with NVBit (#17 "ADR", #43 step 9)

**Question:** Can Frameglass record which bytes each kernel of one captured frame touches,
exactly, with every record accounted for, for any serving engine, and only when a question
needs it?

**Answer: yes, as an on-demand replay.** In plain words: the replay reruns one saved frame
with an NVBit tool loaded into the engine's processes, and keeps, for every traced kernel
launch, the set of 32-byte sectors it read and wrote, plus every allocation the process made.
On two programs where the right answer is known it is exact: every range starts and ends where
the program's allocations and arguments say, and no record is lost. On a real llama-server
frame it traced the 360 attention launches of one frame (165.0 M warp records, 0 lost) and
showed that `flash_attn_tile` reads about 38 MB of distinct bytes per launch, more than the
about 32 MiB L2. It is slow (about 0.5 M warp records per second, so the traced frame took
302 s instead of 1.7 s), which is why it is a replay for one question, limited to the kernels
the question names, and never part of a normal capture.

## Checks

| Check | Result | Evidence |
|---|---|---|
| vectoradd (NVBit's test app, 100,000 doubles): reads a and b, writes c, 800,000 bytes each | 1 launch: the two read ranges and the write range start at the three allocations and are 800,000 bytes long; 9,375 records, 0 lost | [`ground-truth.txt`](command-output/ground-truth.txt), [`ground-truth/vectoradd`](ground-truth/vectoradd/) |
| cache-history benchmark (consumer 8 MiB, N = 0 and 16 MiB): flush reads 256 MiB, consumers read A[0, 8 MiB), producers read 16 MiB of A or B, the timed consumer writes one 32-byte sector of its cycle counter | all 28 launches exact; 4,587,528 records, 0 lost. Negative control: claiming N = 24 MiB makes the check fail (4 producer launches mismatch, exit 1) | same, [`ground-truth/cache-history`](ground-truth/cache-history/) |
| frame window: 6 launches, the arm file present only around launch 2 | only launch 2 traced (65,536 records = 32,768 warps x one load and one store); records outside the window: 0 (see "NVBit on Thor" below) | [`ground-truth/arm-window`](ground-truth/arm-window/) with [`arm_test.cu`](ground-truth/arm-window/arm_test.cu) |
| the compute neighbour (harness/compute_neighbour.cu, the lab trial's control) | 5 kernels, 0 global memory records: it takes GPU time without touching global memory | [`ground-truth/compute-neighbour`](ground-truth/compute-neighbour/) |
| a real frame: llama-server, tenant 0 alone (bundle `20261219-223432-oh-B-r3b`), frame 2, kernels matching `flash_attn` | 5,475 launches in the window (the same count the nsys traces show per frame), 360 traced, 164,978,400 records, 0 lost, all inside the window; 99.7% of traced bytes inside allocations the tool saw made | [`llama-flash-replay`](llama-flash-replay/), [`summary`](command-output/llama-flash-replay-summary.txt) |

**What the real frame shows** ([summary](command-output/llama-flash-replay-summary.txt)):
`flash_attn_tile<72, 72, 32, 1, false>` (the vision encoder's attention) reads 1,019 MB of
distinct bytes over its 27 launches, about 38 MB per launch; `flash_attn_combine_results` reads
1,048 MB. One launch's working set is larger than the L2 (about 32 MiB,
[cache history](../2026-12-19-cache-history/README.md)), so its 97% L2 hit rate alone must come
from reuse within its tiles. This went into the lab trial's evidence.

Frame times of the replay (not measurements: instrumentation slows every traced kernel):
frames 0 and 1 untraced 1,659 ms each, frame 2 traced 302,268 ms, frame 3 untraced 7,727 ms
(the device gate's check still runs in kernels that were instrumented once).

## NVBit on Thor

NVBit 1.8.2 on this Thor keeps running a kernel's instrumented code after
`nvbit_enable_instrumented(ctx, func, false)`: once a kernel ran traced, every later launch was
traced too. NVBit's own `instr_count` tool shows the same (asked to count only launch 2 of 6, it
counted launches 2 to 5). The ADR tool therefore switches tracing with a flag in managed memory
that its injected function checks first; launches outside the window then push nothing. Before
this fix, records outside the window were never written (the outputs stayed correct), but
untraced frames ran fully instrumented (311 s instead of 8 s).

Two other things did not work and were dropped: NVBit's `USE_ASYNC_STREAM` channel deadlocked
on Thor (its copy waits behind the kernel that waits for it), and whole-frame traces stay at
about 0.5 M records per second (the channel hands over 1 MiB at a time while the GPU waits),
after per-sector bitmaps and 32-byte sector-window records cut the host work.

## How it was measured

- Tool: [`visualizer/adr/`](../../visualizer/adr/) (source hash `eec81397d1fc`, built for
  `sm_110` with NVBit 1.8.2, aarch64 release, SHA-256 `c8d2459f...` as published). Replay driver:
  [`visualizer/adr.py`](../../visualizer/adr.py), through `visualizer.capture_worker`, so any
  engine `harness.serving` runs; CUDA graphs off per engine (llama: `GGML_CUDA_DISABLE_GRAPHS=1`).
- The llama replay recorded harness commit `f727f58-dirty`: the uncommitted changes were the
  ADR code itself, committed unchanged 12 minutes later as `df5aaf5` (same tool source hash).
- Ground-truth runs: 2026-12-20 04:07 EST; llama replay 04:08-04:19 EST; GPU otherwise idle
  apart from functional checks of another session (no timing is used here).

## Rebuild

```bash
R=results/2026-12-20-adr-replay
uv run python visualizer/scripts/adr_ground_truth.py vectoradd $R/ground-truth/vectoradd
uv run python visualizer/scripts/adr_ground_truth.py cache-history $R/ground-truth/cache-history 8 0 16
uv run python -m visualizer.adr --summary $R/llama-flash-replay
# a new replay (GPU): build the tool (visualizer/adr/CMakeLists.txt), then
uv run python -m visualizer.adr configs/frameglass_demo_20sm.toml --into BUNDLE --cell fg-n1-alone \
    --frame 2 --kernel-regex flash_attn
```
