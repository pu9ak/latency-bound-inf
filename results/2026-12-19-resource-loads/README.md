# Dedicated CUDA resource loads

The compute and memory co-runners are implemented. A concurrent GPU functional
check now passes for both loads. Resource characterization and the matched S6
comparison remain to be collected. Do not interpret the kernel's declared work
as a measured resource bottleneck.

The compute load uses cuBLAS SGEMM with TF32 tensor math, nonzero initialized
inputs, a default 4096-square matrix and three device buffers. The memory load
uses a coalesced copy kernel over two 512 MiB device buffers. It swaps source
and destination between copies. The working set exceeds the Thor's L2 cache.
Both loads permit a batch count and an inter-batch pause.

CUDA events time each batch. Host CLOCK_MONOTONIC timestamps bracket submission
and completion, so iteration records share the harness clock. The native
process buffers iteration records and writes them when it stops. A readiness
file is published only after allocation, initialization and one synchronized
warmup. Readiness includes PID, mode, SM count, sizes and clock identity.

The controller runs its normal GPU preflight before starting this load. It
waits for verified readiness before starting the measured engine. It records
the binary hash, command, readiness, cleanup and iteration count in the manifest.
Early exit and forced cleanup invalidate a normal cell. Failure and interruption
still stop the owned process. These loads currently support time-slicing;
the loader refuses a resource load combined with MPS sharing.

## Build and select

```bash
/usr/local/cuda/bin/nvcc -O3 -arch=sm_110 setup/gpu_co_runner.cu -lcublas -o /tmp/gpu-co-runner
```

Add these fields to a cell in a normal harness config:

```toml
co_runner = "compute"  # or "memory"
co_runner_bin = "/tmp/gpu-co-runner"
co_runner_size = 4096
co_runner_memory_mib = 512
co_runner_batch = 1
co_runner_pause_ms = 0.0
```

The full [harness regression](harness-tests.txt) passed **377 tests in 50.84 s**.
CPU-side tests verify readiness, stale readiness rejection, early exit, timeout,
forced cleanup, normal cleanup, model failure, interruption and controller
manifest persistence. CUDA compilation also passed. These tests do not establish
actual GPU throughput or physical interruption cleanup.

## GPU functional check, 20 December

[Raw records and commands](functional-shared-20261220-033349/report.json) preserve
the concurrent smoke test. Each load completed one synchronized warmup and two
recorded CUDA batches. Both contexts reported **20 SMs**. Both processes exited
with status zero, and both PIDs were absent after exit. A foreign llama-server
was present and is recorded in the report. No clock policy was changed. These
timings are **ineligible for performance analysis**.

The later identity/energy regression passed [379 tests](../2026-12-20-run-identity/harness-tests.txt).
Real controller interruption now passes the checks below. Standalone resource characterization and S6 remain.

```bash
.venv/bin/python -m pytest harness/tests -q
```

## Remaining physical checks

Run each load alone with clock and activity records. Report measured batch
duration and work rate; use separate counters where available to distinguish
compute activity and memory traffic. Interrupt a real loaded run and verify
that its PID and GPU allocation disappear. Then compare baseline, compute
load and memory load with matched inputs, period, deadline and clock policy
across independent starts. Count every scheduled input and unanswered miss.

## Actual controller interruption, 20 December

Both checks used the actual Stack A controller, a ready CUDA co-runner, and a native model task. After native task completion, the driver sent SIGINT to its own controller. These are functional checks, not performance runs.

| Load | Buffered CUDA batches | Co-runner exit | Surviving owned PIDs | Clock policy |
| --- | ---: | ---: | --- | --- |
| Compute | 551 | 0 | None | Unchanged |
| Memory | 534 | 0 | None | Unchanged |

The incomplete manifests record `KeyboardInterrupt()`, `complete=false`, verified readiness, `stopped=true`, and `exited_early=false`. Both contexts report 20 SMs. The small functional settings are matrix size 512, memory buffer 16 MiB, batch 1, and a 10 ms pause. They do not characterize the default full load.

The [compute report](controller-interrupt-functional-20261220-041743/report.json) and [memory report](controller-interrupt-functional-20261220-041813/report.json) link their manifests and iteration logs. [Compute driver](interrupt_controller.py) and [memory driver](interrupt_controller_memory.py) preserve commands and owned-process checks. Clock settings were read before and after; no clock command ran. All timings are marked ineligible for performance analysis.

An [earlier attempt](controller-interrupt-functional-20261220-041526/report.json) used an HTTP log trigger that this server build did not emit. Its 100-second timeout interrupted the controller and cleanup succeeded. It is retained as an unsuccessful trigger check, not counted as a passing planned interruption test. The two subsequent checks use the server's native task-completion marker.
