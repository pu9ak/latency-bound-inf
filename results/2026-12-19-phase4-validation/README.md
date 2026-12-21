# Phase 4 pilot results

Each workload has 100 measured inference requests per condition across ten paired fresh-process starts. The two conditions enable or disable all optional monitors. Fixed reference monitoring and CPU meters run in both. These are observations under recorded shared-host activity, not an isolated-baseline comparison.

The first attempt was interrupted by a GPU handoff. Three cells (30 measured requests) and an incomplete warmup are retained separately in attempt-1. Their whole matched pairs were excluded by ownership/clock provenance, without examining latency effects. The resumed collection completes the original 100 eligible requests per condition; it is not a statistical extension to 200.

Satellite results contain five paired starts from the earlier observed-background window and five after the renewed handoff. Treat the pooled result as this recorded mixture, not a single isolated population. Robot results are from the earlier window.

![CPU execution by process](figures/cpu-by-process.png)

| Workload | Monitors | N | p50 (ms) | p95 (ms) | p99 (ms) | Max (ms) | p99 − p50 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Satellite | off | 100 | 1427.037 | 1836.981 | 1890.266 | 1918.232 | 463.229 |
| Satellite | on | 100 | 1425.801 | 1434.459 | 1717.544 | 1726.167 | 291.742 |
| Robot | off | 100 | 266.996 | 286.345 | 297.570 | 297.601 | 30.574 |
| Robot | on | 100 | 283.061 | 299.109 | 303.210 | 307.133 | 20.149 |

[Download the CPU process table as CSV](figures/cpu-by-process.csv).

| Workload | Engine p99 difference, on − off (ms) | Exact paired p | Holm-adjusted p | Gate to 200 |
| --- | ---: | ---: | ---: | --- |
| Satellite | -172.723 | 1.00000 | 1.00000 | Stop at 100 |
| Robot | 5.640 | 0.04688 | 0.09375 | Stop at 100 |

| Workload | Optional monitors | Scored deadlines | Misses | Empty control ticks |
| --- | --- | ---: | ---: | ---: |
| Satellite | off | 100 | 0 | — |
| Satellite | on | 100 | 0 | — |
| Robot refills | off | 90 | 0 | 0 |
| Robot refills | on | 90 | 0 | 0 |

Satellite deadlines use scheduled release +20 s, an experimental next-capture cutoff. Robot refills use the remaining-buffer cutoff. Dispatch counts and lateness are separate from refill completion. Warmups and queue priming have no scored application deadline.

| Robot elapsed component | Optional monitors off p99 (ms) | Optional monitors on p99 (ms) |
| --- | ---: | ---: |
| Outside policy worker, including validation | 2.257 | 2.171 |
| Worker queue | 0.296 | 0.310 |
| Worker return to event loop | 0.481 | 0.419 |
| Feeder lateness | 1.254 | 1.085 |

Outside-policy elapsed is computed per request from timestamps, then summarized. It includes wake-up, dispatch, handoff and validation. It does not measure monitoring effects inside the policy interval. Its p99 is not a sum of component p99 values.

Robot counts include ten queue-priming predictions and ninety refill predictions in each condition. Their summaries remain separate in the raw analysis. The prespecified primary test uses all 100 measured predictions; only refills have queue deadlines.

The primary test is a two-sided whole-run label randomization of the engine p99 difference. All 1,024 swaps preserve within-run dependence. Holm correction covers the two workload comparisons at family alpha 0.05. Any additional 100 requests are separate confirmation data. A non-significant result is not evidence of equivalence.

At 100 requests, a distribution-free two-sided 95% population p99 interval has an unbounded upper endpoint even for independent samples. These measurements do not establish the approved 5 ms p99 precision target. The 2 ms apparatus target and 20 ms effect of interest remain soft targets, not automatic pass/fail rules.

![Engine distributions](figures/engine-distributions.png)

![Matched-input CPU comparison](figures/matched-input-cpu.png)

The CPU intervals differ by process role. Server CPU covers decoded input through output generation. Python client CPU covers send through reply, including concurrent Python threads. Stack B runs policy and harness in one Python process, so its client and engine counters overlap. Do not add process p99 values. Blocking waits are excluded from CPU execution, but active GPU polling consumes CPU. CPU-time growth alone does not establish that CPU work caused the latency tail.

## Reproduction and raw evidence

- [Prespecified protocol](pilot/protocol.json)
- [Final sample-size decision](pilot/decision.json)
- [Portable raw CSV tables](tables)
- [Recorded dependency versions](dependency-versions.json)
- [Per-request metrics and test output](pilot/analysis.json)
- [Configurations, logs and CPU-meter sidecars](pilot/configs)
- [Raw cells and dispatch histories](pilot/runs)
- [Progress and exact commands](pilot/progress.json)
- [Pilot provenance](pilot/metadata.json)
- [Independent audit of all 5,500 pilot dispatch decisions](pilot-outcome-audit.json)
- [Input and offline checkpoint fingerprints](input-checkpoint-fingerprints.json)
- [Offline and live reproduction instructions](REPRODUCE.md)
- [Earlier functional fault injection and independent 300-tick oracle](prior-functional/README.md)
- [CPU delay consistency checks](delay-reference.json)
- [Independent robot CUDA completion audit](trace-audit.json)
- [Independent satellite CUDA completion audit](satellite-trace-audit.json)
- [Resumed collection, exclusions and handoff guard](pilot/resume-protocol.json)
- [Resumed source and runtime-library provenance](pilot/metadata-resume.json)
- [Model and projector hashes](model-sha256.json)
- [Trace audit source](audit_trace.py)
- [Campaign source](campaign.py)
- [Cell and CPU-meter source](run_pilot_cell.py)
- [Statistical analysis source](analyse_pilot.py)

Reproduction uses the recorded Thor paths, pinned dataset revision, model hashes and private llama.cpp patch. Do not replay the campaign into an existing output folder. Copy the experiment sources to a fresh artifact root and update the paths explicitly. No issue is closed by this report.

## Co-tenant query CPU calibration

This separate diagnostic measures 100 completed discovery queries. It does not add inference samples. Values are CPU time per query, not per inference.

| Query component | p50 (ms) | p99 (ms) | Maximum (ms) |
| --- | ---: | ---: | ---: |
| nvidia-smi discovery child | 16.211 | 18.163 | 18.622 |
| Python caller | 0.292 | 0.551 | 0.589 |
| Query elapsed, including waiting | 23.832 | 32.777 | 33.458 |

Persistent streaming samplers were not metered per inference. This standalone discovery calibration cannot substitute for their CPU p99. The consumer does not await discovery queries.

## Collection windows and independent starts

These descriptive summaries expose the two satellite windows. Inputs and background conditions differ between windows, so their difference is not a contention effect.

| Window | Workload | Optional monitors | Requests | Engine p50 (ms) | Engine p99 (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| original-window | A | off | 50 | 1427.046 | 1904.391 |
| original-window | A | on | 50 | 1424.425 | 1721.899 |
| post-10:20-handoff | A | off | 50 | 1427.037 | 1445.535 |
| post-10:20-handoff | A | on | 50 | 1427.799 | 1435.216 |
| original-window | B | off | 100 | 266.996 | 297.570 |
| original-window | B | on | 100 | 283.061 | 303.210 |

| Workload | Optional monitors | Fresh starts | Range of start medians (ms) | Range of start maxima (ms) |
| --- | --- | ---: | ---: | ---: |
| A | off | 10 | 1425.061–1837.970 | 1430.118–1918.232 |
| A | on | 10 | 1423.295–1429.752 | 1428.489–1726.167 |
| B | off | 10 | 258.297–273.765 | 270.557–297.601 |
| B | on | 10 | 278.486–290.936 | 291.253–307.133 |

Each start has ten requests. Its maximum is shown as a descriptive repeat outcome, not a precise per-start population p99.

## Remaining checks

- Individual monitor sources were not isolated; the comparison switches all four together.
- Fixed reference monitoring remains in both conditions; absolute observer-free overhead is unknown.
- No randomized uncontended versus deliberately contended comparison was collected.
- Scheduler samples do not distinguish runnable delay from blocking on this host.
- SmolVLA diffusion randomness was not explicitly pinned. Input pairs match; identical output trajectories are not guaranteed.
- The CPU counters include model runtime and active polling. They do not isolate all harness overhead or justify a language rewrite.
- Full Phase 4 and issue closure remain open for these missing acceptance checks.

## Deadline sensitivity to the soft 2 ms envelope

This is a sensitivity calculation, not evidence that actual apparatus error is bounded by 2 ms. Raw deadline verdicts remain unchanged.

| Workload | Monitors | Scored | Within 2 ms of cutoff | Misses if completion shifted −2 / +2 ms |
| --- | --- | ---: | ---: | ---: |
| A | off | 100 | 0 | 0 / 0 |
| A | on | 100 | 0 | 0 / 0 |
| B | off | 90 | 0 | 0 / 0 |
| B | on | 90 | 0 | 0 / 0 |

## Diagnostic CPU flame graphs

Widths are actual on-CPU sample counts, not unprofiled milliseconds. Consecutive frames within one module are collapsed for readability. All stacks contain at least one unresolved or incomplete frame. Raw symbols and unresolved frames remain in the linked JSON; function-level attribution is incomplete.

![Robot sampled CPU module stacks](figures/robot-cpu-flame.png)

[Robot raw stacks](figures/robot-cpu-flame.json): 2,800 samples across four fully captured policy calls. The initial profiler-start call is excluded from this sampled view.

![Satellite client sampled CPU module stacks](figures/satellite-cpu-flame.png)

[Satellite client raw stacks](figures/satellite-cpu-flame.json): 49 samples across two send-to-reply calls. The native server has zero CPU stack samples in this capture; no server flame graph or function-level variance claim is available. Its separate CUDA completion audit is valid. Neither flame graph identifies the unprofiled p99 request causally.

## Reading the CPU and latency tails

The satellite client CPU p99 rises from 7.568 ms with optional monitors off to 74.044 ms with them on. The counters include concurrent sampler threads during send-to-reply. Server CPU p99 is 74.430 versus 76.276 ms. These intervals differ; their percentiles cannot be added.

Robot process CPU p99 is 312.563 versus 335.870 ms, while outside-policy elapsed p99 is 2.257 versus 2.171 ms. Process CPU sums execution across threads, so it can exceed elapsed time. The latter metric does not include observer effects inside the policy call and does not prove the total 2 ms apparatus target.

The satellite engine p99 point estimate is lower with monitors on (1,717.544 versus 1,890.266 ms). This does not establish that monitoring reduced latency: the paired p-value is 1.0. The largest off-arm requests all belong to paired start 0; the largest on-arm requests belong to start 1. Whole-run randomization retains those clustered tails. Input format and native build are fixed across arms; no compression optimization is tested here. The causal source of those engine tails remains unresolved.

| Satellite tail | Pair | Request | Tile | Engine elapsed (ms) | Client CPU (ms) | Server CPU (ms) |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| off | 0 | 8 | 00008 | 1918.232 | 7.204 | 70.243 |
| off | 0 | 6 | 00006 | 1889.984 | 7.408 | 72.557 |
| off | 0 | 2 | 00002 | 1883.190 | 6.566 | 71.379 |
| on | 1 | 0 | 00010 | 1726.167 | 74.476 | 65.823 |
| on | 1 | 1 | 00011 | 1717.456 | 74.039 | 71.174 |
| on | 1 | 2 | 00012 | 1674.181 | 69.555 | 56.096 |

These unprofiled tail requests have CPU counters and background telemetry, but no request-specific CUDA trace. The separate completion traces validate hooks, not the cause of these particular tails. Retain Python provisionally; isolate the monitor source before considering a native rewrite.

The independent pilot oracle checks all 200 satellite labels and 5,500 robot dispatch decisions against nominal action cutoffs, source order and action horizons. All checks pass. A refill installed after a tick’s nominal cutoff cannot replace that tick, even if dispatch wakes later. This verifies replay semantics; it does not validate physical robot safety or unrecorded full prediction tensors.

After the runtime campaign, reporting-only changes preserve measurement scope in cells.csv and expose explicit inference intervals separately from application latency. Legacy records retain unknown engine intervals. The full pre-reporting suite passed 336 tests; the final reporting/collector/analysis subset passed 47 tests. The counts overlap.
