# Source-control worker qualification

All24 functional cells complete: two stacks × no load/small compute load × six source settings. Each cell has a unique run UUID, schema version1, complete terminal records and passing controller functional checks. None is performance eligible.

Stack A schedules one measured image per cell. Stack B dispatches150 ticks per cell,30Hz, with50×6 action chunks and refill threshold25. The real SO100 observations and pinned SmolVLA checkpoint are used. Each source/load block shares a resident model and prepared replay inputs; the policy RNG and state reset between source arms.

The six settings are off, device10ms, device10ms plus memory-clock100ms, tegrastats100ms, GPU utilization100ms, and process polling1s. The small functional co-runner uses matrix512, memory16MiB and pause10ms. This does not characterize the full default load.

The audit verifies complete outcomes, unique identity, action shape, readable CPU counters, co-runner cleanup, and final device-sample coverage after the measurement endpoint. Raw records preserve all warmups and calls, action arrays, helper CPU readings and whole-query child CPU. CPU clocks are read sequentially. The maximum observed thread-minus-process excess is2,547ns; it is retained, not clamped. This is a read-window difference, not a calibrated error bound. Do not add process and worker CPU because their scopes overlap.

An earlier attempt failed before measuring cells because it selected both functional and observed-contention modes. The worker now selects one scope. Its failed records remain archived. No clock policy changed.

The frozen performance protocol is separate:100 scheduled A frames per source/load condition across ten starts;2750 B ticks per condition, with the actual refill count reported. Twenty prespecified process-CPU p99 contrasts use exact paired-block tests and Holm correction. Only corrected significance permits a separate independent confirmation. Shared functional timings cannot establish source overhead, acceptable rates, deadline impact, population p99 precision, or an isolated baseline.

The driver now has detached ownership recovery and an independent guardian. Three CPU-only subprocess checks pass. Production sampler choices in DESIGN.md remain provisional until the source-off/on campaign and profiling checks succeed.

Reproduce the functional record audit from this result directory on Thor:

```bash
../../.venv/bin/python audit_functional.py /home/pulak/Desktop/issue8-source-controls-20261220/functional-20261220-041954
```

The saved protocol and worker retain original Thor paths for provenance. GPU reruns require a fresh coordination window. Do not run the performance campaign merely by copying these functional settings.
