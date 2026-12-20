# Perturbation test: does profiling change the frame? (#17 "Perturbation", #43)

**Question:** Do nsys, nsys with SoC DRAM sampling, and nsys with CUDA memory tracking change
tenant 0's frame time or kernel order, within a tolerance fixed in advance?

**Answer: equivalent within the tolerance, on the 3 registered rounds (1, 2 and 3b); Nsight
Compute not tested.** In plain words: each profiling mode adds about 4–5 ms to a 1.42 s frame
(0.3%), well inside the ±1.0% allowed, and every profiled run's median stays inside the
unprofiled range widened by 0.5%. Inside each CUDA stream the kernels run in exactly the same
order with and without the extra collectors; the interleaving between the two streams varies,
but equally between two runs of the same mode, so it is ordinary scheduling, not the profiler.

Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md) (committed `973724d` before round 3,
amended `e2cda96` before any round-3 run, and `82f5c2b` before round 3b).

| Pre-registered criterion | Result | Evidence |
|---|---|---|
| (1) each mode's mean of run medians within ±1.0% of unprofiled (1,417.0 ms, 3 runs 1,416.0–1,418.4) | nsys +4.9 ms (+0.34%), nsys + SoC +4.3 ms (+0.30%), nsys + CUDA memory +4.6 ms (+0.32%), n = 3 runs each: **pass** | [`overhead-rounds-1-2-3b.txt`](command-output/overhead-rounds-1-2-3b.txt) |
| (2) every profiled run median inside the unprofiled range ±0.5% (1,408.9–1,425.5 ms) | 1,420.7–1,422.4 ms (9 runs): **pass** | same |
| order: frame 2's kernel sequence the same across traced runs | overall start order: **differs** in all 9 runs, also between runs of one mode. Within each stream: **identical** in all 9 (4,458 language-model and 1,017 vision-encoder launches) | [`kernel-order-rounds-1-2-3b.txt`](command-output/kernel-order-rounds-1-2-3b.txt) |
| budget: 3 rounds | **3 rounds count: 1, 2 and 3b.** Round 3 (08:13–08:24) is invalid and left out: a Frameglass service left running from the attach test held the server port, so the three nsys captures could not start their own server and the unprofiled run measured that service instead. Round 3b (22:34–22:46 EST, order B D C A from seed 20261220) replaces it under amendment 2. | below |

**Deviations from the pre-registration:** (a) round 3 was run again as round 3b (amendment 2,
committed before the run); the first amendment had said no run would be added. (b) The order check was registered as the overall start
order. After seeing it differ, the per-stream comparison was added; it is reported as an added
analysis, and the registered check is reported as failed, with the reason the data show (same-
mode repeats differ just as much).

## Not tested

- **Nsight Compute arm:** ncu repeats run `llama-mtmd-cli`, not the server, and replay each kernel;
  they give no comparable frame time (pre-registered as not tested).
- Launch gaps were not compared (no tolerance was registered for them).

## Settings

Tenant 0 alone on 20 SMs, one tile, T = 10 s, clocks pinned (GPU 1,386, memory 4,266 MHz).
Rounds 1 and 2 at 06:20–06:45 EST, 2026-12-19, in the order A B C D D C B A (A unprofiled, B nsys,
C + SoC, D + CUDA memory); captures and raw files in
[2026-12-19-memory-e5-e6-overhead](../2026-12-19-memory-e5-e6-overhead/README.md).
Round 3b at 22:34–22:46 EST in the order B D C A; its captures are in [`captures/`](captures/)
(nsys reports on the Thor, checksums in `raw-files.sha256`) and its unprofiled cell in
[`unprofiled/`](unprofiled/). Every capture's GPU preflight passed (peak load 0–1%), no capture
warned of another process on the GPU, and the unprofiled cell recorded no co-tenant at any send.
The 2-round outputs (`overhead-rounds-1-2.txt`, `kernel-order.txt`) stay as they were first reported.

## Rebuild

```bash
P=/data/projects/rohan/profiles   # raw files on the Thor
E=results/2026-12-19-memory-e5-e6-overhead/unprofiled; R=results/2026-12-19-perturbation
uv run python visualizer/scripts/overhead.py --unprofiled $E/*/ $R/unprofiled/*/ \
    --captures $P/*-oh-[BCD]-r[12] $P/*-oh-[BCD]-r3b > $R/command-output/overhead-rounds-1-2-3b.txt
uv run python visualizer/scripts/kernel_order.py --frame 2 $P/*-oh-[BCD]-r[12] $P/*-oh-[BCD]-r3b \
    > $R/command-output/kernel-order-rounds-1-2-3b.txt
```
