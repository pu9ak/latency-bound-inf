# Perturbation test: does profiling change the frame? (#17 "Perturbation", #43)

**Question:** Do nsys, nsys with SoC DRAM sampling, and nsys with CUDA memory tracking change
tenant 0's frame time or kernel order, within a tolerance fixed in advance?

**Answer: equivalent within the tolerance, on 2 rounds; round 3 was lost to a bug; Nsight
Compute not tested.** In plain words: each profiling mode adds about 4 ms to a 1.42 s frame
(0.3%), well inside the ±1.0% allowed, and every profiled run's median stays inside the
unprofiled range widened by 0.5%. Inside each CUDA stream the kernels run in exactly the same
order with and without the extra collectors; the interleaving between the two streams varies,
but equally between two runs of the same mode, so it is ordinary scheduling, not the profiler.

Pre-registration: [`PREREGISTRATION.md`](PREREGISTRATION.md) (committed `973724d` before round 3,
amended `e2cda96` before any round-3 run).

| Pre-registered criterion | Result | Evidence |
|---|---|---|
| (1) each mode's mean of run medians within ±1.0% of unprofiled (1,417.2 ms) | nsys +0.31%, nsys + SoC +0.30%, nsys + CUDA memory +0.29%: **pass** | [`overhead-rounds-1-2.txt`](command-output/overhead-rounds-1-2.txt) |
| (2) every profiled run median inside the unprofiled range ±0.5% (1,408.9–1,425.5 ms) | 1,421.0–1,422.1 ms (6 runs): **pass** | same |
| order: frame 2's kernel sequence the same across traced runs | overall start order: **differs** in all 6 runs, also between two runs of one mode (nsys r1 against r2). Within each stream: **identical** in all 6 (4,458 language-model and 1,017 vision-encoder launches) | [`kernel-order.txt`](command-output/kernel-order.txt) |
| budget: 3 rounds | **2 rounds count.** Round 3 (08:13–08:24) is invalid: a Frameglass service left running from the attach test held the server port, so the three nsys captures could not start their own server and the unprofiled run measured that service instead. Under the amendment no run was added after the handover. | below |

**Deviation from the pre-registration:** the order check was registered as the overall start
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

## Rebuild

```bash
P=/data/projects/rohan/profiles   # raw files on the Thor
uv run python visualizer/scripts/kernel_order.py --frame 2 $P/*-oh-[BCD]-r[12] \
    > results/2026-12-19-perturbation/command-output/kernel-order.txt
```
