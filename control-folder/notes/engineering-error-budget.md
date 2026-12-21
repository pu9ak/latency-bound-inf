# Engineering error budget with approved soft targets

Prepared 18 December 2026. The user approved the numerical targets as soft research targets. They guide investigation and reporting. Exceeding a target does not automatically reject a run, require a rewrite or prevent research. Measurement validity depends on whether uncertainty changes the conclusion. Read it with [measurement-contract.md](measurement-contract.md).

I recommend a smallest effect of interest of 20 ms in end-to-end p99 latency between conditions. It is about 2.4% of the 833.33 ms initial robot refill budget, 1.33% of the 1.5 s satellite stress cutoff and 0.10% of the 20 s satellite cutoff. It also represents 60% of one 30 Hz control tick. This is small enough to distinguish changes that could affect a control tick, while remaining an explicit research resolution rather than requiring unbounded precision.

The reason for 20 ms is experimental scope. The approved applications supply deadlines, but do not determine the smallest useful latency difference. If the research needs to resolve 10 ms, the apparatus target below tightens to 1 ms. If only effects of at least 50 ms matter, it can relax to 5 ms. No accepted or discarded host measurements justify selecting one of these resolutions.

Use 2 ms as a provisional p99 target for additional latency introduced by the apparatus, equal to 10% of the 20 ms effect. This includes feeder delays and extra monitoring, timing and logging work. Ordinary image decode, preprocessing and inference-serving CPU work remain part of application latency. Their magnitude has no arbitrary cap. Attribute their tails and retain them in end-to-end results.

| Proposed apparatus allocation | Absolute target | Of 833.33 ms refill | Of 1.5 s stress | Of 20 s cutoff | Of 20 ms effect |
| --- | --- | --- | --- | --- | --- |
| Feeder wake and scheduler delay | 1.0 ms | 0.120% | 0.0667% | 0.0050% | 5.0% |
| Extra Python handoff and bookkeeping | 0.4 ms | 0.048% | 0.0267% | 0.0020% | 2.0% |
| Incremental logging and telemetry effect | 0.3 ms | 0.036% | 0.0200% | 0.0015% | 1.5% |
| Timestamp and cross-tool alignment uncertainty | 0.1 ms | 0.012% | 0.0067% | 0.0005% | 0.5% |
| Unattributed reserve | 0.2 ms | 0.024% | 0.0133% | 0.0010% | 1.0% |
| Total engineering target | 2.0 ms | 0.240% | 0.1333% | 0.0100% | 10.0% |

These allocations are planning allocations, not independent percentile limits that can simply be added. Measure total apparatus delay per request using a controlled reference and repeat the on/off experiment with the actual model workload. Quantiles do not add. CPU execution, runnable delay and blocking are components of the same intervals and must not be double-counted. Timestamp uncertainty concerns measurement error, whereas feeder jitter is actual time spent before work begins.

Robot refill budgets change with the number of remaining valid commands. Recompute percentages against each recorded budget. A nearly empty buffer can have much less slack than 833.33 ms. The 30 Hz consumer needs its own dispatch-lateness distribution. A full missed tick is an outcome requiring inspection even if the request p99 meets the target. Report maximum observed delay and every such tick. No finite sample maximum proves a worst-case bound.

The CPU question is whether additional apparatus CPU work creates a tail large enough to change deadline classification or conceal the 20 ms effect. Per process, report scheduled CPU time, runnable scheduling delay, blocking and synchronization separately. Use p50, p95, p99, maximum and p99 minus median. Sum thread CPU intervals for a process within a request, but retain the timeline because concurrent CPU work does not add directly to elapsed latency. GPU process presence alone cannot attribute an interfering kernel.

Compare the measured difference between conditions using paired input sequences and alternating blocks. Retain an unchanged baseline repeat. My proposed precision target is a 95% confidence interval half-width of at most 5 ms for the difference in p99, one quarter of the 20 ms effect. This statistical target is separate from the 2 ms apparatus target. Use independent run or block resampling with a defensible block length to account for temporal correlation. Do not count repeated tiles as independent inputs or combine different SM counts, builds or power configurations.

The user changed the initial campaign on 19 December: start with 100 measured requests per workload and condition. Advance to a total of 200 only if the prespecified paired condition comparison is statistically significant. Do not increase merely because precision is unresolved. Report non-significant results as inconclusive where equivalence or tail precision remains unestablished. Treat additional data as a confirmation set to avoid unadjusted repeated testing. Do not tune deadlines to produce misses.

The observer target is met when its estimated shift and uncertainty fit within its allocation, the overall apparatus target holds, and it leaves the research conclusion unchanged. A non-significant on/off comparison does not establish equivalence. If 0.3 ms cannot be resolved, say the monitoring budget is unverified and either collect more evidence or propose a revised allocation within the total.

Keep observed deadline verdicts exact. Additionally rescore with the proposed 2 ms apparatus envelope to identify sensitive frames. Inspect every frame within that envelope, report the resulting miss-count range and state whether the comparison changes. Never subtract estimated apparatus latency from the published raw time or automatically forgive a late frame. For starvation, show whether ambiguous installation or dispatch ordering changes an empty tick.

| Verification item | Evidence needed | Present status |
| --- | --- | --- |
| Injected delay recovery | Delay at release, preparation, response and publication recovered within 0.1 ms measured uncertainty | 100 CPU delay references recorded; maximum call/return padding 13.814 microseconds. Full-path recovery uncertainty remains unresolved |
| Feeder and dispatch | Isolated request and consumer timings under approved model loads | Unverified |
| CPU tail attribution | Corresponding process scheduling and GPU trace for tail requests | Process CPU counters and partial sampled stacks recorded. No isolated budget result; runnable versus blocking remains unresolved |
| Observer equivalence | Paired on/off bounds below 0.3 ms and total delay below 2 ms at p99 | Unverified |
| Timestamp agreement | Calibrated mapping and residuals at or below 0.1 ms | Diagnostic host-to-trace brackets: 20.407 microseconds for B and 21.705 for A. Not total device-clock uncertainty |
| Repeatability and effect resolution | Independent runs and interval half-width at or below 5 ms | Ten paired starts per condition recorded; corrected tests do not permit extension. The 5 ms precision target remains unresolved |
| Deadline integrity | Correct missing-result accounting, stale-slot rejection, boundary and interruption checks | Regression tests cover several cases. Full independent consumer review remains |

Continue functional GPU checks while Thor is shared, with explicit provenance and no timing conclusions. Use isolated execution to estimate apparatus effects and uncertainty. Stage 4 can now measure how close the harness comes to these targets. If an allocation is exceeded, first identify its cause and whether conclusions change. A native timer, another process or different language requires that evidence.

The approved soft targets are a 20 ms effect of interest, 2 ms additional apparatus delay at p99, and a 5 ms confidence interval half-width. Retain measured values and explain deviations. The preparation boundaries remain those of the current implementation pending a more specific codec input requirement.

The [100-request pilot](../../results/2026-12-19-phase4-validation/README.md) records actual CPU and elapsed-time tails, deadline sensitivity, exclusions and remaining checks. The ±2 ms calculation is sensitivity analysis, not proof of a bounded error.
