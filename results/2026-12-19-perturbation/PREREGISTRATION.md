# Perturbation test: pre-registration (#17 "Perturbation", #43), written 2026-12-19 07:35 EST

Written and committed before round 3 runs. Rounds 1 and 2 already ran (02:20–06:45 EST,
`results/2026-12-19-memory-e5-e6-overhead`, mirrored order A B C D D C B A).

- **Modes:** A unprofiled (harness controller, 20 frames, records only), B nsys (CUDA trace),
  C nsys + SoC metrics, D nsys + CUDA memory usage (B-D: `visualizer.capture`, 10 frames).
  All: tenant 0 alone on 20 SMs, one tile, T = 10 s, clocks pinned (GPU 1,386, memory 4,266 MHz),
  same input, warm-up and cadence; clocks and preflight recorded per run.
- **Nsight Compute arm:** not run. ncu repeats run `llama-mtmd-cli`, not the server, and replay
  each kernel many times: it gives no comparable frame time. Recorded as not tested.
- **Round 3:** one run per mode in a shuffled order (seed 20261219: printed by the queue).
- **Statistic:** per run, the median warm frame time (frames after the first); per mode, the
  mean of the run medians over all rounds (3 runs).
- **Tolerance:** timing is equivalent when, for each profiled mode, (1) the mean of its run
  medians is within ±1.0% of unprofiled, and (2) every one of its run medians lies inside the
  unprofiled runs' range widened by ±0.5%.
- **Order check:** each traced frame's kernels in the same order as in the other traced runs (the
  kernel-name sequence of frame 2 compared across runs).
- **Budget:** 3 rounds. If the tolerance fails or the GPU is shared, report "inconclusive at the
  budget", not more rounds.

## Amendment, 07:27 EST (before any round 3 run)

Round 3 waits behind other GPU work and must stop at the 08:40 gate for the 08:55 handover to
Codex. If the gate stops it partway, the test uses the runs that completed: modes with only two
runs are judged on two, and the report says "round 3 incomplete at the budget". No run is added
after the handover for this test.

## Amendment 2, 22:34 EST (before any new run)

Round 3 (08:13–08:24) was not stopped by the gate: it ran, but it is invalid, because a
Frameglass service left running by a bug held the server port (see the README). The first
amendment said no run would be added after the handover; Pulak asked at 22:31 for the GPU items
of #43, including a valid third round. So round 3 is run once more ("r3b"), in a new shuffled order
(seed 20261220), with the same modes, settings, statistic and tolerance as registered. The
analysis uses rounds 1, 2 and 3b; the invalid round 3 stays out. Reported as a deviation.
