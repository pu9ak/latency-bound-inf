# Isolation at the shared-memory level on GPUs: a literature review

Written 2026-12-20 for the latency-bound inference thesis. Question: when tenants share one GPU, how
can the memory side (L2 cache, memory controllers and DRAM bandwidth, and on an integrated SoC the
DRAM shared with the CPU) be isolated, and what does each approach cost? Sources are listed at the
end; several are preprints, and some numbers come from abstracts. Check the primary paper before
citing a number.

## Why compute partitioning is not enough

Splitting the SMs (MPS partitions, libsmctrl, green contexts) leaves the L2 cache, the memory
controllers and DRAM bandwidth shared. The first software isolation paper on GPUs (FGPU, RTAS 2019)
states it directly: "compute resource partitioning alone was not enough for performance isolation."
Under MPS, runtimes of co-located applications varied by 135% on average; with memory partitioned
as well, by 9%. A 2026 preprint measures MPS degrading by about 30% under memory contention, which
MIG removes. Our own runs agree: under MPS with busy neighbours, Nsight Compute's L2 and DRAM
counters for tenant 0 are device-wide and did not repeat between rounds (results/2026-12-19-memory-ncu).

## The approaches

### 1. Time-slicing: isolation in time, not in the cache

Only one context runs at a time, so tenants never share SMs or bandwidth at the same instant. They
do share the cache across turns. A Tegra scheduling paper (GCAPS) names register-file saving and
cache flushing as the main costs of a GPU context switch. No source we found states authoritatively
whether NVIDIA flushes or invalidates L2 on every time-slice switch.

Our lab trial (results/2026-12-20-lab-fa-l2-timeslice) bears on exactly this. Neighbours that take
time slices but touch no global memory lowered tenant 0's `flash_attn_tile` L2 hit rate from about
97% to 93.5%. Busy llama-server neighbours lowered it to 90.6%. Roughly half the loss comes with the
switching itself, the rest with the neighbours' data. That fits a flush on switch plus eviction,
on Thor. It is a measured result we can add to this literature.

### 2. MPS: spatial compute partitioning, shared memory side

MPS runs clients concurrently and can cap each client's SMs, but L2, memory controllers and
bandwidth stay shared. MPS also gives no fault isolation. Bakita and Anderson (RTAS 2024) reverse
engineer how MPS partitions internally and document pitfalls, for example two 50% partitions placed
on the same half of the GPU. Their follow-ups (libsmctrl, RTAS 2023; nvtaskset, ECRTS 2025) give
finer, enforced compute partitions with sub-microsecond overhead, but they too partition compute
only.

### 3. MIG: hardware partitioning of L2 slices, memory controllers and bandwidth

MIG gives each instance dedicated SMs, L2 slices and memory controllers. It is the only mechanism
that isolates bandwidth in hardware.

- **Costs.** Partitions are static and coarse. Bakita and Anderson measure 6-15% inherent overhead.
  CUDA's L2 set-aside (approach 5) is disabled in MIG mode.
- **Not perfectly isolated.** A USENIX Security paper ("Behind Bars") shows cross-instance L2
  interference: memory barriers in one instance change load timings in another, across L2
  partitions. A 2026 study of Blackwell locality domains found its no-interference assumption for
  MIG-style partitions not supported by measurement.
- **New on Thor.** NVIDIA added MIG for Jetson AGX Thor in JetPack 7.2 (L4T R39.2): two instances
  "with dedicated compute, cache, and memory bandwidth", pitched at running latency-critical robot
  workloads next to best-effort models. Early forum reports describe rough edges: MIG cannot be
  enabled while the GPU is in use; a "GPU requires reset" failure needed a reboot; nvidia-smi gives
  no per-instance memory breakdown. Our Thor runs L4T R39.2.1, so this is within reach. How MIG
  divides bandwidth on an integrated SoC, where the "memory controllers" are the SoC's LPDDR5X
  channels shared with the CPU, is not documented. We found no published measurement of it.

### 4. Software cache and channel colouring

The GPU equivalent of CPU page colouring: place each tenant's data so that it maps to disjoint L2
sets or DRAM channels.

- **FGPU** (Jain et al., RTAS 2019) partitions L2 and DRAM by page colouring on several NVIDIA
  GPUs, together with compute partitioning. It reports the 135% to 9% variation result above.
- **SGDRC / Missile** (PPoPP 2025; the arXiv preprint was titled Missile) reverse-engineers NVIDIA's
  VRAM channel hash. It colours at 2 KiB granularity (finer than the 4 KiB MMU page) to remove
  channel conflicts, and adds dynamic SM masking. Reported: 99.0% average SLO attainment, up to 50%
  lower tail latency for latency-sensitive services, and up to 2.36x (abstract) or 6.1x (preprint)
  best-effort throughput. It targets GPUs without MIG.
- **Limits.**
  - Colouring needs the model-specific channel hash, which must be reverse engineered per GPU.
  - It is cooperative: every tenant must use the colouring allocator. Bakita and Anderson count this
    as a lack of isolation from misbehaving tasks.
  - It costs capacity: each tenant gets only its colours.
  - On an integrated SoC such as Thor, GPU memory is system DRAM managed by the OS. Colouring would
    have to cover the CPU-side allocator and the LPDDR5X channel interleaving too. No source covered
    this.

### 5. Cache residency control: priority, not isolation

CUDA's L2 set-aside (`cudaAccessPolicyWindow`, compute capability 8.0 and later) reserves part of L2
(up to 75%) for "persisting" accesses.

- **It gives priority, not isolation.** Normal accesses still use the set-aside when it is idle.
  Which accesses persist is chosen at random with probability `hitRatio`. Two streams with
  overlapping windows can still evict each other. Persisting lines can outlive their use.
- **Practical limits.** Under MPS the set-aside size is fixed at server start through an environment
  variable; under MIG the feature is disabled. We found no published real-time evaluation of it
  (latency variance under contention).
- **Relevance to us.** It could protect a small, hot working set of a latency-critical tenant. It
  cannot protect `flash_attn_tile`, whose working set (about 38 MB per launch, ADR replay) already
  exceeds the about 32 MiB L2.

### 6. Integrated SoCs: the CPU and the GPU share DRAM

On Jetson the CPU, GPU and other engines (DLA, video, VIC) share one DRAM subsystem.

- **The size of the effect.** On Jetson TX2, memory-intensive CPU co-runners slowed GPU kernels by
  up to 3x.
- **CPU-side regulation.**
  - MemGuard gives each CPU core a bandwidth budget and stalls it when the budget is exceeded.
  - BWLOCK++ (ECRTS 2018) throttles CPU bandwidth while a critical GPU kernel runs, using a "memory
    bandwidth lock" inserted by instrumentation. A throttle-aware CPU scheduler limits the loss.
  - Later work makes the budget dynamic (Aghilinasab et al.) or regulates from memory-controller
    utilisation, with hardware-assisted GPU throttling on Tegra X1 (BandWatch, RTCSA 2023 slides).
- **Orin and later.**
  - HaX-CoNN (2024) maps DNN layers across GPU and DLA with contention awareness, cutting memory
    contention by up to 45%.
  - A 2026 Orin NX preprint finds that the memory clock (EMC DVFS state) alone shifts median
    latency by up to 45%, so the memory clock is an isolation variable too. This matches what we
    saw when another user's DVFS sweep held the Thor's clocks for hours.
  - Nothing comparable is published for Thor yet.
- **Our data.** E6 (CPU memory hog) and the cache-history results (an effective L2 of about
  32 MiB) are Thor measurements of this kind.

### 7. Not isolating: bounding the interference instead

"Making Powerful Enemies on NVIDIA GPUs" (RTSS 2022) builds worst-case co-runners to bound the
interference a task can suffer, instead of partitioning. This is useful when no partitioning
mechanism exists or its cost is too high.

## Summary

| Mechanism | Compute | L2 | Bandwidth / channels | CPU-GPU DRAM (SoC) | Cost / catch |
|---|---|---|---|---|---|
| Time-slicing | in time | shared across turns; flushed or disturbed on switch (GCAPS; our trial) | in time | no | switch overhead, cold cache each turn |
| MPS (+ SM caps, libsmctrl, nvtaskset) | spatial | shared | shared | no | no memory isolation, no fault isolation |
| MIG (datacenter; Thor since JetPack 7.2) | spatial | partitioned | partitioned | not documented | static, coarse, 6-15% overhead, residual leakage |
| Page / channel colouring (FGPU, SGDRC) | (with SM masking) | partitioned in software | partitioned in software | not covered | reverse-engineered hash, cooperative, capacity loss |
| L2 set-aside | none | priority for a window | none | no | probabilistic, disabled under MIG |
| MemGuard / BWLOCK++ / BandWatch | none | none | CPU side regulated | yes | CPU throughput loss |

## Gaps this thesis can fill

1. **Thor MIG on an integrated SoC.** Does MIG's "dedicated memory bandwidth" hold against CPU
   memory hogs and against the other instance? How much of the 6-15% overhead and of the residual
   L2 leakage carries over? Our harness has the cells (E5/E6, the lab's compute neighbour) and
   Frameglass the counters (SoC DRAM, Nsight Compute per instance).
2. **What a time-slice switch does to L2 on Tegra.** Our compute-only neighbour separates switching
   from data eviction. A repeat with neighbours of controlled footprint, and with ADR replays of the
   neighbours, would measure what survives a switch.
3. **Colouring on unified memory.** Whether LPDDR5X channel interleaving on Thor can be coloured
   from user space, and at what capacity cost.
4. **A memory-clock / DVFS row.** The memory clock moves latency as much as contention does (Orin
   NX: up to 45%), so isolation results need the clock policy fixed and recorded (our captures
   record it).
5. **L2 set-aside for a latency-critical tenant under MPS.** No real-time evaluation exists; it fits
   small working sets (the action expert's activations), not the vision encoder's attention.

## Sources

- Jain, Baek, Wang, Rajkumar. Fractional GPUs: Software-Based Compute and Memory Bandwidth Reservation for GPUs. RTAS 2019. https://www.ri.cmu.edu/publications/fractional-gpus-software-based-compute-and-memory-bandwidth-reservation-for-gpus
- SGDRC: Software-Defined Dynamic Resource Control for Concurrent DNN Inference on NVIDIA GPUs. PPoPP 2025. https://arxiv.org/html/2407.13996 ; https://people.cs.vt.edu/~huaicheng/p/ppopp25-sgdrc.pdf
- Missile (earlier title of the same arXiv paper): https://www.emergentmind.com/articles/2407.13996
- Bakita, Anderson. Hardware Compute Partitioning on NVIDIA GPUs (libsmctrl). RTAS 2023. https://www.cs.unc.edu/~jbakita/rtas23.pdf
- Bakita, Anderson. Demystifying NVIDIA GPU Internals to Enable Reliable GPU Management. RTAS 2024. https://www.cs.unc.edu/~jbakita/rtas24.pdf
- Bakita, Anderson. Hardware Compute Partitioning on NVIDIA GPUs for Composable Systems (nvtaskset). ECRTS 2025. https://www.cs.unc.edu/~jbakita/ecrts25.pdf
- Making Powerful Enemies on NVIDIA GPUs. RTSS 2022. https://www.cs.unc.edu/~anderson/papers/rtss22a.pdf
- Behind Bars: A Side-Channel Attack on NVIDIA MIG Cache Partitioning Using Memory Barriers. USENIX Security. https://www.usenix.org/node/317866
- MIG versus MPS under memory contention (2026 preprint). https://arxiv.org/html/2604.22430v2
- Characterizing CUDA Locality Domains on Blackwell GPUs. https://arxiv.org/pdf/2611.07535
- MIGPerf. https://arxiv.org/pdf/2301.00407
- NVIDIA Jetson Linux developer guide: Multi-Instance GPU (R39.2.2). https://docs.nvidia.com/jetson/archives/r39.2.2/DeveloperGuide/SD/MiG.html
- NVIDIA blog, JetPack 7.2. https://developer.nvidia.com/blog/deploy-agentic-ready-ai-at-the-edge-with-memory-efficiency-in-nvidia-jetpack-7-2
- NVIDIA forums: Jetson Thor MIG support, first impression. https://forums.developer.nvidia.com/t/jetson-thor-mig-support-first-impression/372822
- CUDA Programming Guide: L2 Cache Control. https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/l2-cache-control.html
- GCAPS: GPU Context-Aware Preemptive Priority-based Scheduling for Real-Time Tasks. https://arxiv.org/pdf/2406.05221
- Ali, Yun. Protecting Real-Time GPU Kernels on Integrated CPU-GPU SoC Platforms (BWLOCK++). ECRTS 2018. https://arxiv.org/pdf/1712.08738 ; https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.ECRTS.2018.19
- Dynamic memory-bandwidth regulation (Aghilinasab et al.). https://par.nsf.gov/servlets/purl/10267567
- BandWatch (RTCSA 2023 slides). https://ittc.ku.edu/~heechul/papers/bandwatch-rtcsa2023-slides.pdf
- HaX-CoNN. https://arxiv.org/html/2308.05869v2
- Review of DNN schedulers on Jetson. https://arxiv.org/html/2506.01377v1
- Memory clock (EMC) and latency on Orin NX (2026 preprint). https://arxiv.org/html/2606.16106
- Memory interference on Tegra boards (Modena preprint). https://iris.unimore.it/bitstream/11380/1227099/2/rtcsapreprintdraft.pdf
- Towards Efficient and Practical GPU Multitasking (survey). https://arxiv.org/html/2508.08448v1
- Dissecting the NVIDIA Blackwell Architecture with Microbenchmarks. https://arxiv.org/pdf/2507.10789
