# Phase 4 progress, 19 December 2026

Phase 4 remains open. Real-model integration has succeeded on the earlier
commit. The new engine completion hooks still require real GPU validation.
No shared-host functional run is used here to estimate performance.

## Completed evidence

The functional artifact is at `/home/pulak/Desktop/phase4-20261219/README.md`.
It identifies clean source commit `e2a37d4e3b7a13e130a6e0c80e200b44a5937475`
and preserves raw records, configurations, logs, an independent oracle and
the action-delivery figure. These local artifacts have not been published
as permanent results links.

| Check | Observation | Scope |
| --- | --- | --- |
| Real SmolVLA baseline | Five valid 50-action chunks; commands on all 150 ticks | Functional integration |
| Delayed and invalid replies | Expired refill and non-finite refill rejected; 52 empty ticks retained; later recovery | Fault handling |
| Independent reconstruction | All 300 dispatch ticks match the action horizon and installation history | Command selection and expiration |
| Real satellite adapter | Four valid labels | Existing HTTP integration, not the selected engine boundary |
| Python regression subset after observer controls | 96 passed in 17.55 s | CPU-only clients, records, config, collection and controller tests |
| Final engine-boundary tests | Eight passed in 0.16 s | Worker queueing, delayed event-loop delivery, stream transport, clock/order checks and retained deadline scoring |

The two test rows overlap. Do not add their counts. Neither row measures
GPU performance or calibrated hardware timing accuracy.

## Changes ready for review

LeRobot now timestamps decoded input submission, worker start and complete
CPU output on the host monotonic clock. The existing receipt and usable
installation timestamps remain separate. Worker queueing is included in
`inference_latency_s`; delayed event-loop delivery is excluded from that
engine interval and remains visible in application latency.

The record and collected CSV preserve all three events. Missing hooks remain
missing. Invalid output has no successful inference latency. The application
deadline still uses scheduled release and usable installation. A short model
interval cannot erase a late wake or a late installation.

The optional `harness.monitors` list selects `device`, `tegrastats`, `gpu_util`
and `processes` independently. Defaults retain all four. An empty list disables
these observers while preserving request records, absolute deadlines, errors,
overwrites and control ticks. Each manifest records the selection. A disabled
observer is not evidence that the host was uncontended. Use a fixed reference
monitor in all comparison arms.

The [private satellite server patch](../../patches/llama-server-engine-boundary/README.md)
adds an explicit decoded single-PNG boundary. It is pinned to its own source
revision. Its native build and real GPU checks are pending. The HTTP client
accepts only the named boundary and host clock, ordered inside the client
interval. An unmodified server produces no engine interval.

Reproduce the CPU checks from the worktree root:

```sh
uv run pytest -q harness/tests/test_engine_boundary.py \
  harness/tests/test_stack_b.py harness/tests/test_results.py \
  harness/tests/test_serving.py harness/tests/test_records.py \
  harness/tests/test_config.py harness/tests/test_preflight.py
```

## GPU coordination

The existing Claude session is `Visualizer/frameglass wrap-up`. Its live
handoff document is `/home/pulak/Desktop/GPU_COORDINATION.md`; status is
`/home/pulak/Desktop/GPU_STATUS_FRAMEGLASS.md`. Estimates changed from 05:15
to 06:15 EST during preparation. An estimated finish is not a handoff.

Claude acknowledged the reservation and will record completion in the shared
file. Codex requested a ten-minute gap at a clean experiment boundary. No new
Codex GPU job has started. Its private two-job native build was stopped when
Claude announced timing-sensitive captures; the partial build is preserved.
No existing workload, clock setting or MPS configuration was changed by Codex.

## Next checks, in order

1. Obtain the explicit handoff. Check live profilers, GPU holders and actual
   clocks. Record the environment before, during and after each check.
2. Complete the private native build. Record source, patch and executable
   hashes. Validate unchanged inputs and a complete synchronized output.
3. Rerun the short real-model functional checks with the new engine events.
   Verify ordering, host clock containment and complete raw records. Keep
   these checks outside performance tables.
4. Inject delays before submission, inside engine processing and after engine
   readiness. Verify which interval contains each delay. Record actual delay
   and residual against a reference; requested sleep duration is insufficient.
5. Use short randomized matched observer on/off blocks under recorded periodic
   background activity. Keep inputs, model build, release policy and reference
   monitor fixed. Match background phase and clock state; retain unmatched
   blocks as diagnostic data. Preserve time dependence in uncertainty estimates.
6. Trace selected requests to separate CPU execution, runnable delay, blocking,
   GPU execution and synchronization. Use profiling controls, not profiled
   request times as an unprofiled baseline.
7. Start the approved larger campaign only after those checks. Start with 100
   measured requests per workload and condition across paired independent starts.
   Robot dispatch ticks are a separate denominator. Assess p99 uncertainty and
   correlation before deciding whether more samples are needed.

A free GPU is not required to test correctness or recover injected delays.
Recorded contention can also support a conditional observer-effect estimate
with randomization and comparable blocks. An uncontended reference is required
to quantify the effect of adding contention. The current profiling queue,
with changing tenants, clocks and serialization, supplies neither reference.
Do not use it as an opportunistic baseline.

Retain the approved soft targets: 20 ms effect of interest, 2 ms apparatus p99
and 5 ms confidence-interval half-width. Report deviations and uncertainty.
Keep phase 4 and the issues open until the required evidence is available.

## Approved pilot update

The GPU was explicitly handed to Codex at 04:31 EST. Both new adapters have now passed real functional checks: five robot chunks with 150 commands, and four satellite labels with ordered engine events and valid native CPU counters. The corrected process-local robot trace preserved all 150 commands; its data are diagnostic, not performance evidence.

Pulak changed the campaign to 100 requests per workload/condition, then a total of 200 only after a statistically significant paired condition difference. The pilot compares all optional monitors on versus off across ten paired fresh-process starts. Its primary statistic is the p99 engine interval difference. Whole-run label randomization preserves within-run dependence; Holm correction covers both workloads. Any additional 100 requests are confirmation data. Invalid or missing results must not be silently excluded to make the comparison evaluable.

The external protocol is saved before collection at `/home/pulak/Desktop/phase4-20261219-engine-boundary/pilot/protocol.json`. The optional `--observed-contention` mode retains actual busy preflight readings, permits the recorded shared-host study without waiting, and tags that scope. It still rejects unreadable GPU measurements. It never declares the host isolated.
