# Do deadlines on a shared-memory SoC need a memory-traffic limit?

Protocol, 2026-12-24, revised after the [audit of its design decisions](../notes/design-decisions.md). Only feasibility checks have run. **[M]** measured, **[R]** read, **[A]** assumed or calculated.

## Claim

On a Jetson AGX Thor, a camera pipeline on the CPU and a model on the GPU make each other miss deadlines through shared DRAM. Pinned cores, a GPU partition and fixed clocks do not prevent it. Limiting memory traffic does.

**Current evidence supports only half of this.** I expect the cameras to miss; whether the model does is open (see Predictions). [Ripple](https://arxiv.org/abs/2611.01067) argues it should not on a similar chip, because the GPU wins memory arbitration [R].

## What is known, and what would be new

| Source | Already shown [R] | Not shown |
|---|---|---|
| [EdgePace](https://arxiv.org/abs/2610.37307) | An LLM makes CPU sensor work miss on Thor; pausing the LLM reduces misses | Its compute-against-memory control ran only on Orin Nano; the LLM's own slowdown |
| Ripple | On DGX Spark, LLM decode slows CPU tasks 1.7–2.5×; none on an H200 with separate memory | Memory counters: its chip exposes none |
| [BWLOCK++](https://arxiv.org/abs/1712.08738) | On TX2, synthetic CPU traffic slows GPU kernels up to 3×; limiting it helps | Real sensor work; current hardware |

**New here:** both programs' misses in one run on Thor, with no-traffic controls and measured traffic.

## Answers so far

**1. Traffic.** Thor's DRAM peak is 273 GB/s; the GPU reads at most 256 GB/s [M].

| Workload | DRAM traffic | Basis |
|---|---|---|
| **pi0.5 compiled** (3.6B parameters) | at least 75 GB/s | [A] 12 GB of weights read per 160 ms call (3 camera views, 5 steps) |
| OpenVLA-OFT (7.7B) | at least 62 GB/s | [A] 15 GB of weights per 250 ms call, from [VLA-HWBench](https://arxiv.org/abs/2610.34717) [R] |
| 8B LLM, decoding | about 184 GB/s | [A] 39 tokens/s [R] × 4.7 GB of 4-bit weights |
| Cameras: 14 real 1080p streams, OpenCV in colour | **17–19 GB/s** on 10 cores | [M] functional runs |
| EdgePace comparison: 30 streams, software decode, brightness only | 20–25 GB/s on 10 cores | [M] functional runs |

The DRAM counters match known CPU and GPU reads within 3% [M].

**2. Position on the bandwidth–latency curve.** Not answered: the curve needs a quiet machine. By demand alone, the cameras plus LLM decode reach about 80% of the 256 GB/s the GPU can read.

**3. SmolVLA next to CPU copies at 127 GB/s:** 8.8 ms more GPU kernel time per refill (+13%, 95% interval 8.0–9.7, 13 pairs), and 10.9 ms more GPU idle time, which varied from 0.3 to 17.6 ms [M].

## Experiment

**Cameras:** 14 streams at 30 Hz, the most in NVIDIA's edge benchmark ([VSS](https://docs.nvidia.com/vss/3.3.0/appendix/performance/agent-workflows/alert-verification-performance) [R]), of a real site recording ([MEVA](https://arxiv.org/abs/2012.00914)). For each frame, OpenCV converts to colour and computes motion statistics. A period is missed if any stream is late. Deadline: one camera period, **33.3 ms** as in EdgePace.

**The pictures are decoded before the run.** Thor's hardware decoder runs a GPU kernel for every picture (46 µs, about 2% of GPU time at 14 streams [M]), outside the model's partition. With it, a slower model could be blamed on GPU sharing. Replayed pictures cause nearly the same CPU traffic (41–44 against 47–48 MB per frame [M]). G1 also runs the live decoder, to show what this leaves out: next to a labmate's GPU job it already missed 6–25% of periods [M].

**Main model: Llama-3.1-8B**, 4-bit, 246 tokens in, 16 out, every 1.6 s, with a 1.6 s freshness deadline, all as in EdgePace [R]. It runs on 8 SMs (about 1.1 s alone [A]), and again on all 20, where it has room to spare.

**The VLAs get a robot's CPU work instead of video streams** ([plan](vla-robot-tests.md)), and only if they meet their deadlines alone in G1:

- **pi0.5**, compiled, 5 denoising steps, on 20 SMs. A call every **500 ms** ([pi0](https://arxiv.org/abs/2410.24164) [R]), deadline **200 ms**: the longest delay Physical Intelligence trains for ([paper](https://arxiv.org/abs/2512.05964), on pi0.6 [R]). We also report misses at 500 ms, when the robot runs out of actions. Expected p99 alone: 175–180 ms [A].
- **OpenVLA-OFT**, period and deadline **0.4 s**: our LIBERO checkpoint gives 8 actions, at 20 Hz ([paper](https://arxiv.org/abs/2502.19645) [R]). Expected alone: about 0.35 s on 14 SMs [A].

**Fixed in every arm:** cameras on 10 pinned cores, model host threads on 2 others, GPU and memory clocks pinned, and one MPS partition. The arms run on 8 SMs; A2 and A3 also run on 20, so that the result does not rest on a model that barely meets its deadline.

| Arm | Cameras | Model | Extra load | Isolates |
|---|---|---|---|---|
| A1 / A2 | yes / – | – / yes | – | baselines |
| A3 | yes | yes | – | the effect |
| A4 | – | yes | CPU arithmetic, cameras' cores and CPU time | CPU time, power |
| A5 | yes | – | GPU arithmetic, model's partition and busy time | GPU occupancy, power |
| A6 | yes | yes | traffic cap | the fix |

**The cap (A6).** We found no hardware bandwidth limit on Thor, so the cap is software. Cameras get a byte budget every 0.25 ms, enforced by their own cache counters. Llama pauses between layers once it has spent its bytes. Pausing lowers GPU occupancy, so A6 counts as a memory fix only if A5 shows that occupancy does no harm. We choose caps only after G1 finds an effect: the lowest under which each side alone still meets its deadline. **Known limit:** so that A3 and A6 differ only in the pauses, Llama waits for the GPU after every layer in all arms, which ordinary engines do not do. Its cost is not measured yet.

**Sample.** 10 blocks of all arms in random order, 60 s per run. The run is the unit, because misses cluster within a request. Ten paired runs detect a shift of about one standard deviation with 80% power.

## Checks that do not rely on us

1. **Reproduce EdgePace.** Without partition or cap, Llama-3.1-8B with 30 software-decoded streams should miss about 9.3% (from its reported 2.04% after a 78.1% cut). Accept 5–19%, with under 0.5% for cameras alone. We lack its code and quantization, so a failure would mean only that our rig differs.
2. **Predict first.** Measure CPU and GPU latency against traffic ([Mess](https://arxiv.org/abs/2405.10170) method); commit predicted slowdowns for A3 and A6 before the main run.
3. **Confirm traffic.** Log DRAM counters, calibrated on copies of known size: A4 and A5 add under 5 GB/s.

## Predictions and kill criteria

| Part of the claim | Prediction [A] | Drop it if |
|---|---|---|
| Model makes cameras miss | open: less than EdgePace's 9%, as 14 streams take about 20 of their 33 ms [M] | A3 − A1 is under 1 point, or A5 reproduces over half of it |
| Cameras make model miss | **no**: the median call must slow by about 50% | A3 − A2 is under 1 point, or A4 reproduces over half of it |
| Limiting traffic fixes it | yes, if the first row holds | A6 removes under half the added misses, or makes either side miss more |

If only row 2 fails: *GPU models break CPU deadlines, and partitioning the GPU does not help.* If row 1 fails, we drop the claim for this workload and report the traffic at which the curve predicts misses. We do not substitute memcpy. The 1-point and one-half limits are our choice, fixed before any run.

## Machine time (Thor to ourselves)

**Done:** G1, G2, caps (`results/2026-12-24-memory-isolation-1` to `-3`). **Queued:** pilot, 28 min; main run, 140 min; [VLA tests](vla-robot-tests.md), 6 h 30 min. **Every agreed run is completed whatever the limits above say** (Pulak, 2026-12-24): we report which failed and choose the claim afterwards. Other people's CPU and GPU use is recorded in every run, and results are given with and without disturbed runs ([limits](vla-robot-tests.md)).

## Paper figure (one dot per block, DRAM traffic under each arm)

```
 (a) Camera frames missed (%)          (b) Model answer time
  |  _     #      _      _              |- - - - - - - - - - - - deadline
  |  A1    A3     A5     A6             |  A2     A3      A4      A6
   alone +model +GPU   capped             alone  +cams  +CPU    capped
```
