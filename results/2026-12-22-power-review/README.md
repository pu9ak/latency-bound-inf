# Issue10: real energy reporting at one mode

**Current evidence supports power/energy reporting, not the two-mode S8 comparison.** The active mode is readable with unprivileged nvpmodel -q:120W, ID1. The remaining privilege requirement concerns applying and restoring another mode, not reading the mode. Earlier sudo-query failures must not be interpreted as proof that ordinary queries are blocked.

![Power and performance](power-performance.png)

| Workload / load | Inputs / answers | Misses / scored | Scored latency (ms) | Board mean W range | Board total J | Board J / answer |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A / none | 40/40 | 0/40 | 1415.85 | 35.73–36.50 | 6700.95 | 167.52 |
| A / compute | 40/40 | 0/40 | 3011.68 | 67.58–71.10 | 13411.29 | 335.28 |
| B / none | 40/40 | 0/36 | 180.52 | 28.13–28.94 | 1065.10 | 26.63 |
| B / compute | 40/40 | 0/36 | 255.64 | 71.39–73.09 | 2733.93 | 68.35 |

A is satellite; B is robot. Each row aggregates four complete independent starts using the same10ms device sampler. Load compute is a dedicated GPU co-runner. Latency is the median of per-run medians over scored requests; robot priming is excluded from latency. B counts include four priming answers plus36 scored refills per condition. Total energy is summed over the four complete workload windows. Mean power shows the range across runs, not a confidence interval.

## Measurement scope

Each run records120W before/during/after. No power-mode transition occurred. The current query's ID is1; old manifests preserve mode names rather than inventing missing ID readings. Power samples bracket every integrated workload window in these16 runs. GPU-rail and board-rail results are both retained in energy.json; do not add them together.

Energy spans first scheduled release through measurement return, including idle gaps and all emitted requests, excluding setup and warmup. Robot priming remains part of that full workload. Board energy includes the compute co-runner, measurement processes and other host activity; it is not tenant-exclusive inference energy. A sampler's own overhead is part of the measured apparatus. The existing zero-answer tests mark energy per answer unavailable, not zero; these particular runs all have answers.

The numerical comparison changes load, not power mode. It therefore cannot establish an effect of changing the power limit or complete S8. A profile name such as120W is not a measurement of instantaneous board power.

## Remaining acceptance evidence

Software transitions verify names/IDs, fail before inference on a mismatch and attempt restoration after normal exit, failure and interruption. Existing tests simulate those state changes; physical restoration after a real mode transition remains unverified. The integrated suite previously passed450 tests.

Physical S8 still requires an approved second profile and authorized noninteractive application/restoration. The saved sudo policy lists clock and profiler commands but no NOPASSWD nvpmodel mode-change command. No privilege rule was changed, no mode change was attempted and no reboot was requested. Lower profiles can also change CPU availability and GPU gating, so they must not be described as changing a power limit alone.

## Reproduce

From the repository root:

```bash
.venv/bin/python results/2026-12-22-power-review/audit_energy.py
.venv/bin/python results/2026-12-22-power-review/plot.py
```

The script reads archived pilot worker reports and the manifest, request and power CSV copies in raw/. It recomputes workload energy using the tested harness integrator and preserves power CSV hashes. It executes only the read-only nvpmodel -q query. No GPU run or privileged change is needed. No issue is closed.
