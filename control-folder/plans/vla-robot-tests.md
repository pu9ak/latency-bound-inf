# VLA tests with robot cameras and robot CPU work

Built and queued on 2026-12-24; Pulak approved the plan, Ripple's tasks and running it to the end the same day. It replaces the 30 video streams next to pi0.5 and OpenVLA-OFT.
Sources and quotes: [design-decisions](../notes/design-decisions.md). **[M]** measured, **[R]** read, **[A]** our choice.

## Question

On a robot that runs its VLA on board, do the VLA and the robot's CPU work slow each other down, or make each other miss deadlines, through shared DRAM? The arms, the pinned clocks and the paired blocks are those of the [main protocol](memory-isolation-motivation.md).

## What runs on the CPU

**The robot's cameras, which feed the VLA** (core 13). Four raw 640x480 colour streams at 30 fps, as Physical Intelligence's ALOHA code reads them [R], replayed from a real ALOHA recording (`lerobot/aloha_static_coffee`). Each frame is copied and shrunk with its shape kept to 256x256, the input size that both checkpoints declare; the models shrink further themselves. The newest pictures go to the VLA in place of random noise. Traffic is 0.3 GB/s [M]: **these cameras cannot cause contention by themselves.** They run in both workloads.

**CPU work with a deadline**, two kinds, run separately:

| | `perception`, after [Ripple](https://arxiv.org/abs/2611.01067) (Robotic1) | `tracking`, after EdgePace |
|---|---|---|
| Work | costmap, nearest neighbours, stereo depth | a Panda arm follows a target on a 4 cm circle |
| Input | one real KITTI drive (2011_09_26_0048) | 656x656 colour and depth, rendered before the run |
| Period | 100 ms [R] | 50 ms [R] |
| Deadline | 1.5 x p99 of all three running with the GPU idle, at most the period [R] | 40 ms [R] |
| Published effect | LLM decoding slows CPU tasks 1.7-2.5x on DGX Spark [R] | 9.56% missed on Thor next to Qwen3-8B [R] |

| Task | Cores | What it does [A] | Traffic per job [M] | Ripple [R] | Time alone, p50 [M] |
|---|---:|---|---:|---:|---:|
| costmap | 4 | Nav2-style: ray clearing, marking, inflation; 240x240 m at 5 cm | 1.15 GB | 1.1 GB | 42 ms |
| kdnn | 2 | KD-tree of 11 scans; 5 neighbours for every 16th point; 3 alignment rounds | 258 MB | 250 MB | 18 ms |
| sgm | 3 | OpenCV semi-global matching, full mode, half of KITTI's size, 64 disparities | 391 MB | 370 MB | 16 ms |
| tracking | 1 | colour mask, target from depth, inverse kinematics, 50 ms of MuJoCo physics | 23 MB | - | 4 ms |

Sizes were set to Ripple's traffic per job (all within 7%), before any run next to a model. Times are from short tests with the cores at full clock while a labmate used the GPU. Sizes are settings (`[sensor.robot.options]`), so the load can be scaled up later; a scaled run must be labelled as ours, not Ripple's.

**What the paper must say.** Ripple does not publish its code or inputs, and EdgePace does not publish its processing steps. Ours match their published numbers, not their programs. The tracking miss rate is **not comparable with EdgePace's 9.56%**.

## The models

| | Period | Deadline | Partition | Why |
|---|---|---|---|---|
| pi0.5 | 500 ms | 200 ms, also reported at 500 ms | 20 SMs | 25 actions at 50 Hz; 200 ms is the longest delay trained for [R] |
| OpenVLA-OFT | 400 ms | 400 ms | 14 SMs | 8 actions at LIBERO's 20 Hz [R] |

Both meet their deadlines alone (G1): p99 133 and 262 ms [M].

## Arms and caps

Per model: the model alone (A2, shared by both workloads), then for each workload A1 robot alone, A3 both, A4 model + CPU arithmetic, A5 robot + GPU arithmetic, A6 both capped. 11 cells of 60 s, 10 blocks in random order.

Caps are the lowest tried with which each side meets its deadline alone [M]: costmap 35, kdnn 20, sgm 35, tracking 1 GB/s; the cameras are never capped. (Raised on 2026-12-25, before the first full run: in the check, 30, 15 and 25 made the costmap miss 2%, kdnn 87% and stereo 93% of deadlines.) OpenVLA-OFT 45 GB/s, by calculation; `oft-robot-capped-alone` checks it. pi0.5 cannot be capped (one compiled graph has nowhere to pause), so its A6 caps the CPU side only.

## Interference from other people's programs

- **GPU:** every process that holds GPU memory is recorded once a second. A run with somebody else's is not used, the job stops, and gpuq runs the missing cells when the GPU is free again.
- **CPU:** nothing can keep others off our cores, so `interference.csv` records each other program's CPU time, once a second, and how long our own threads were ready but had no core. A run is marked disturbed if others used over 2% of the measured cores, or over 10% in any one second (set before the first such run). After the pilot, and before the main run, we added a third limit: the sensor's threads waited for a core over 0.1% of the time. A labmate's shell loop had gone unseen, as its programs live under a second. A fourth limit, set at the same time, catches programs that disturb us through memory alone: over 2% of the seconds with CPU memory traffic more than 10 GB/s above the run's quiet level. Results are reported with and without disturbed runs.
- **Per job:** `robot.csv` has the time each job waited for a core, so a late job can be traced to another program or not.

## Prediction

Written before the runs: pi0.5 (at least 75 GB/s) plus the mix (about 19 GB/s) is some 37% of the GPU's 256 GB/s ceiling, so **few or no misses**, and a p99 slowdown of 5-20% for the perception tasks. Tracking should show little. We report the result whichever way it goes; no rule stops the runs.

## Steps

| Step | What | Thor time |
|---|---|---:|
| `robots-check` | one block of each model: faults, matched CPU time, caps | 43 min |
| `robots` | 10 blocks, in four jobs: both models' first five blocks, then the rest | 350 min |

Read them with `harness.isolation robot DIR [--undisturbed]` and `harness.isolation interference DIR`. Saved as `results/2026-12-24-memory-isolation-6-robot-policies`.
