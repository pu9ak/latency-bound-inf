# Dedicated CUDA resource loads

The compute and memory co-runners are implemented. Hardware characterization
and the matched S6 comparison remain to be collected. Do not interpret the
kernel's declared work as a measured resource bottleneck.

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
