> **Superseded 2026-12-20 evening:** the paper now follows this plan, with three corrections. The [6,4,2] margin is 12.6%
> (5/4.44), not 11%. The idle-clock effect points to the GPU clock, not the memory clock. In SmolVLA the large matrix
> multiplies slow under CPU copies, not the element-wise kernels (E4 traces).

# Reframing the final paper as a study: what slowed inference, and what did not

Written 2026-12-20, 21:40 ET, for Pulak. Proposed takeaway: on the Thor, the SM share sets the
median and can be predicted; once it is fixed, what is left is memory traffic, and the CPU's
traffic reaches the GPU through shared DRAM where no GPU sharing mechanism can stop it. That
motivates memory isolation at the OS level.

## 1. The ledger

Every perturbation we measured, as a slowdown of the measured tenant. All numbers come from
result READMEs; paths are at the end.

### Slowed it down

| Cause | Workload | Effect | Control that rules out the obvious alternative | Source |
|---|---|---|---|---|
| Fewer SMs | Gemma | t(n) = 295 + 24,862/n ms; held-out 20-SM boot −0.2% | fitted on one boot, tested on another | S4, held-out |
| Time-slicing with 1 busy peer | Gemma | 2.14× median (E1, 9 matched starts) | an equal share would be 2.0× | E1 |
| Time-slicing with 2 busy peers | Gemma | holds the GPU 1,454 of 4,577 ms; every frame misses at D = 3 s | context-switch records | Frameglass, S1 |
| CPU memory traffic (4 threads memcpy, ~128 GB/s) | SmolVLA | +11% median, slower in **10 of 10** episodes; p99 199 → 231 ms | CPU arithmetic load on the same 4 cores: +1.7% | E2 BM vs BC vs B0 |
| CPU memory traffic | SmolVLA freshness | 499 against 451 stale ticks over 10 episodes (+4.8 per episode); 0 empty ticks | BC 455 | E2 dispatch scores |
| CPU memory traffic | Gemma frame | +6.0% (1,420.7 → 1,505.8 ms) | none (CPU and memory load not separated) | E6 |
| CPU memory traffic | memory-bound kernels | +42% to +62%; tracks each kernel's memory-stall share (Spearman +0.72, 10 groups) | `flash_attn_tile` +0.1% | E6, memory-ncu |
| Time-slice turns evict L2 | Gemma attention | DRAM reads 4.1× for the same work, kernel +5%; L2 hit 96.0 → 90.6% | compute-only neighbour: 93.5% (half the drop comes from switching alone) | E5, lab trial |
| MPS neighbours' memory traffic | Gemma memory-bound families | normalization +13%, element-wise +7%, copy +7% | attention +0.6% | memory-first-look E4 |
| Idle GPU clock (default governor) | SmolVLA | +78.4 ms at 1 Hz (189.6 → 269.4), Holm p = 0.004 | pinned clocks: +1.0 ms | idle-gap |
| Idle GPU clock | Gemma | first 141–176 ms of each frame at 315 MHz | pinned: 131 ms faster | memory-first-look, S4 |
| Old llama.cpp build | Gemma | 1.95× slower (1,536 → 788 ms) | same tiles, 57/60 same label | build A/B |
| Frames queueing (T close to frame time) | Gemma | T = 2 s: 52 late + 8 overwritten of 60 | pre-registered | S2 |

### Did not slow it down (or barely)

| Tried | Workload | Effect | Source |
|---|---|---|---|
| CPU arithmetic load on 4 cores, no memory traffic | SmolVLA | +1.7% median; stale ticks 455 against 451 | E2 BC |
| A second Gemma on its own 10-SM MPS partition | Gemma | 1.028× median | E3 P1/P0 |
| Busy MPS neighbours, whole frame | Gemma | +1.1% (4,461 → 4,510 ms) | memory-first-look E4 |
| CPU memory traffic on the attention kernel | Gemma | +0.1% | E6 |
| Time-slicing on the *relative* tail | Gemma | spread shrinks; p99 below the scaled prediction | E1 |
| Resident idle neighbours | Gemma | L2 hit 96.0% (about the alone value) | lab trial |
| Five models resident at once | Gemma | 35.8 GB of 122 GB; fits | E5 |
| Profiling (nsys, + SoC DRAM, + CUDA memory) | Gemma | +0.3% (pre-registered ±1%) | perturbation |
| Optional monitors | both | no significant p99 change (Holm p = 1.0 and 0.09) | phase4 pilot |
| Pinning the host buffer | Gemma | 3.1 ms per frame | memory-first-look E8 |

Every row in both tables has an internal control, so a reader can see that we tested for effects
and reported nulls. That is what makes it read as a study.

## 2. Does the current data motivate OS-level memory isolation? A critical read

**What supports it.**

1. **The CPU is the hole.** E2 is the cleanest result we have. The same four cores, with the same
   occupancy, slow SmolVLA by 1.7% doing arithmetic and by 11% streaming memory, in every episode.
   That isolates memory traffic from CPU occupancy, which E6 could not do. Neither MPS nor MIG
   limits CPU traffic, and the processes, their memory and the memory clock all belong to the OS.
2. **Compute partitioning works for compute**, which is what makes memory visible. Under MPS a
   second Gemma costs 1–3%. Our capacity model already explains the median, so what is left over
   is a clean residual.
3. **The effect follows memory-boundness.** The kernel-level slowdown tracks memory-stall share,
   so the effect is mechanistic, not noise. Element-wise-heavy models (SmolVLA, 38% of kernel time)
   are hit harder than attention-heavy ones (Gemma).
4. **It eats the margin the admission rule leaves.** The [6,4,2] partition at D = 5 s predicts
   4.44 s, an 11% margin. E2's memory slowdown is 11–14%. The capacity model has no memory term.

**What does not support it yet, and what a reviewer would say.**

1. **No deadline was missed because of memory.** E2 had 0 misses and 0 empty ticks, and +4.8 stale
   ticks per episode, below the 9-tick threshold we set ourselves. For Gemma the frame-level effect
   is 6%. The honest claim is "memory traffic eats the margin", not "memory traffic causes misses".
   The margin argument above crosses workloads (a Gemma partition, a SmolVLA slowdown), so it is
   arithmetic, not a measurement.
2. **The stressor is extreme.** About 128 GB/s is half the DRAM's peak. The plan's own estimate for
   four 1080p cameras at 30 Hz is about 1.5 GB/s. Without a dose-response, a reviewer can dismiss
   the effect as an artefact of the stressor.
3. **Attribution to DRAM is not measured yet.** BC against BM rules out CPU occupancy, but not
   power, thermals or the memory clock. The E4 BC/BM traces (running now) carry the DRAM counters.
4. **GPU-side memory interference is small for Gemma.** Under MPS it is 1–3% per frame, and
   time-slicing's 4.1× DRAM traffic costs only 5% on the attention kernel. The paper must not claim
   that GPU tenants interfere through memory in a way that matters. The story is CPU→GPU.
5. **"Which clock" is open.** The idle-gap ablation pinned CPU, GPU and memory clocks together.
   Linking it to the memory-clock governor (an OS policy) needs an experiment that pins only the
   memory clock.
6. **MIG on the Thor is untested.** It is a technology preview in JetPack 7.2, and forum users
   report hangs and wrong SM counts. "MIG does not stop CPU traffic" follows from how MIG is
   defined, but a reviewer will want it measured.
7. **Scope.** Background-observational campaign on a shared GPU, one Thor, synthetic stressors and
   replayed inputs.

**Verdict.** The data motivate OS-level memory isolation if the paper claims exactly this: the
compute share is predictable and partitionable, and the leftover slowdown follows memory traffic,
the largest measured part of which comes from the CPU through a path no GPU mechanism covers.
They do not yet show that this leftover causes deadline misses. The paper should say that
plainly and name the experiment that would show it.

## 3. What the paper would look like

Title stays **Latency-Bound Inference on GPUs**. Fence-style, as a study.

- **Abstract.** What slows latency-bound inference on a shared Thor, and what does not. Two
  findings: the SM share sets the median and can be predicted (held-out boot −0.2%). Once it is
  fixed, the leftover follows memory traffic, and CPU memory traffic slows a robot policy by 11%
  in every episode while CPU load alone costs 1.7%. No GPU mechanism controls it, so isolation
  has to come from the OS.
- **I. Introduction.** Motivation (unchanged), Current Limitations (GPU sharing splits only
  compute; on an SoC the CPU shares DRAM; existing memory isolation is either GPU-only or CPU-only
  and is not deadline-aware), Key Insight (the change of mind: interference → capacity → memory
  is what is left), Our Approach (harness, Frameglass, one perturbation at a time with a matched
  control), Overview of Results (the ledger in five sentences), Contributions.
- **II. Background.** Terms; the Thor (shared DRAM, both clocks); sharing mechanisms; memory
  isolation (the paragraph added tonight).
- **III. Methodology.** Measurement contract, Frameglass, and the study design: each perturbation
  next to its control (BC/BM, compute-only/Gemma neighbour, idle/busy, pinned/default, profiled/not).
- **IV. What sets the median: the SM share.** S1, S4, held-out boot, E1, E3, the Frameglass
  time-slice figure. The capacity model moves here as an analysis tool; the admission rule becomes
  one paragraph ("sizing a partition", the D = 5 s result).
- **V. What slows a fixed share: memory.** GPU neighbours under MPS (small), time-slice L2 eviction
  (E5, lab trial), CPU memory traffic (E6 kernels, E2 SmolVLA), which kernels and why
  (stall-share correlation), clocks.
- **VI. What did not.** The null table and a paragraph.
- **VII. Implications: memory isolation in the OS.** Why the GPU cannot fix it (mechanism ×
  resource table); the margin arithmetic; what OS isolation must give (CPU bandwidth regulation
  that knows a GPU deadline, as BWLOCK++ does, a memory-clock policy, and a memory term in
  admission); the full paper's experiments.
- **VIII. Discussion and conclusion.** Limitations as in §2 above.

**New figure.** A slowdown ledger: one bar per perturbation, as % slowdown, grouped by resource
(SM share, memory, clock, measurement), with the controls drawn next to each. It would be Fig. 1
and make the study visible at a glance. It can be built from the existing raw data.

## 4. Experiments that would close the gaps (for the full paper, or tonight if a window opens)

1. **A rule-sized partition plus BM** (Gemma on a partition sized to a ~10% margin, and SmolVLA):
   does memory traffic turn into misses? A few cells of 60 frames. This is the one result that
   turns the argument into a measurement.
2. **Dose-response** of BM: 1, 2, 4 threads, or paced to about 1.5, 10, 50 and 128 GB/s.
3. **E4 BC/BM traces** (running): DRAM counters for the attribution.
4. **Pin only the memory clock** in the idle-gap set-up.
5. **MIG on the Thor with BM** (full paper; needs an idle GPU and probably a reboot).

## Sources

- E1/E3: `thor-four-experiments-campaign/analysis/e1-e3-results.md`, `tail_summary.csv`
- E2: `thor-four-experiments-campaign/analysis/requests.csv`, `dispatch_scores.csv` (computed
  2026-12-20; median of per-episode median ratios, send to last token)
- E5/E6: `latency-bound-inf-frameglass/results/2026-12-19-memory-e5-e6-overhead/README.md`
- Kernel stalls: `.../2026-12-19-memory-ncu/README.md`; MPS families: `.../2026-12-18-memory-first-look/README.md`
- L2: `.../2026-12-19-cache-history`, `.../2026-12-20-lab-fa-l2-timeslice`
- Profiling: `.../2026-12-19-perturbation`; monitors: `latency-bound-inf/results/2026-12-19-phase4-validation`
- Literature: `latency-bound-inf-frameglass/control-folder/notes/memory-isolation-literature.md`
