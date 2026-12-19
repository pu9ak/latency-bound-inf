# Harness readiness and remaining validation

This records stages 4–6 of the approved investigation. The error budget uses soft research targets. A target deviation calls for an explanation of its effect on conclusions. A broken deadline convention or missing outcome requires a correction.

| Intervention | Classification | Evidence and expected benefit | Cost | Falsifiable check |
| --- | --- | --- | --- | --- |
| Python orchestration | Retain provisionally | Controlled tests support the corrected scheduling and scoring behavior. Isolated tail accuracy remains unverified | Existing implementation | Repeated isolated runs show apparatus delay and uncertainty small enough to distinguish the approved effect |
| Scheduled deadlines and usable completion | Required, implemented | Injected late wakes previously moved the deadline. Empty replies could pass. Fixed cutoffs and validation preserve intended outcomes | Small, including compatibility and report changes | Delayed release and invalid response tests reproduce the expected misses without shifting cutoffs |
| Robot queue and source tracking | Required, implemented for replay | Periodic returned chunks could not expose starvation. Tick-indexed commands distinguish late refills from empty ticks | Moderate | Independent schedule oracle agrees on executed commands, expiration, starvation and source age |
| Buffered logging | Retain | Requests and dispatch records stay in memory and are written after measurement | Small | Paired logging variants preserve the experimental conclusion and record completeness |
| Telemetry sampling | Required architecture change implemented, overhead conditional | Consumer no longer awaits process discovery. A background thread still competes for CPU resources | Small | Hold the query open while a reply completes. Then measure actual observer effect on isolated hardware |
| Native C/Rust component | Conditional | No accepted evidence identifies a language bottleneck that changes the research conclusion | Moderate to high | Moving the identified component reduces the causal error without changing input, quality or clock semantics |
| CPU affinity | Conditional | Migration and runnable delay have not been established as consequential | Low, with experiment configuration cost | Matched pinned and unpinned runs reduce attributable timing uncertainty or ambiguous verdicts |
| Real-time scheduling | Conditional | No demonstrated scheduler limitation for approved budgets | Moderate, requires controlled priorities | Matched runs reduce problematic runnable delay without starving sampling or service work |
| PREEMPT_RT | Conditional | Kernel scheduling has not been established as the limiting component | High | Kernel comparison changes the identified delay and improves validity beyond simpler interventions |
| Fixed-size image payload | Diagnostic only | Changing compression changes application CPU work and transfer bytes. Earlier shared-host timings are excluded | Low | Pixel-identical payloads identify decoding or transfer variation while quality and output shape stay fixed |
| Transport change | Conditional | HTTP processing is part of A's defined serving path. B is in-process | Moderate | Paired transport experiment resolves consequential apparatus variation while preserving intended deployment scope |

The initial GPU validation runs are functional only. They may execute while Thor is shared. Each run must record its purpose, code version and local patch, configuration, model identity, input identity, outcomes and progress before expensive calls. An external time limit bounds a stalled driver or model load. A timeout is an unsuccessful attempt, never evidence of bad isolated performance.

Run the smallest useful functional sequence first. Load the approved policy, verify two real camera views and six joint inputs, require finite 50 × 6 output, then run the actual queue. Exercise invalid output and a delayed refill with controlled injected events. Verify continued tick progression, expired-slot removal, source ordering and error records. Compare collector output with the original records. Do the equivalent label and missing-result checks for A. Independent tests must cover interrupt and truncated input cases before freezing.

Use coordinated access for the following paired experiments. Correctness and delay recovery can run under contention. Randomized matched observer trials can estimate overhead conditional on recorded background activity. An uncontended reference remains necessary to estimate the effect of adding contention. Do not mix active profiler captures or clock changes into a reference. Run with fixed model build, precision, SM count, power setting, task and input sequence. Retain monitoring metadata for the full interval. Flag unexpected activity and exclude the affected pair from isolated comparisons.

| Experiment | Main check | Evidence required |
| --- | --- | --- |
| Known delay reference | Recover release, preparation, response and publication delays | Independent reference plus measured timestamps, residuals and tool calibration |
| Observer on/off | Detect perturbation from each sampler and tracing tool | Alternating pairs and unchanged baseline repeats, with equivalence uncertainty |
| Identical input | Separate temporal system variation from changing inputs | Independent run starts with the same observation sequence |
| Representative input | Quantify input-related CPU and service variance | Full approved input set and per-input paired comparisons |
| Single versus paired tenants | Establish effects of intentional contention | Common first-release barrier, both tenants scored independently, actual overlap recorded |

Use the synchronized host intervals as elapsed service measurements. Use scheduler events to separate scheduled CPU time, runnable delay and blocking. Match GPU events to requests to distinguish execution and synchronization. Never subtract independent process p99 values from end-to-end p99. Inspect individual tail requests and account for tracing overhead with a paired control.

The approved initial campaign now targets 100 measured inference requests per workload and condition. Use paired independent starts. For B, dispatch ticks are not inference requests. Report actual request counts, episode resets, startup costs and refill counts. Do not wrap episodes or call repeated frames independent samples.

At the approved 20 s period, 100 Stack A requests require about 33.3 minutes per condition before setup and warmup. Preserve this cadence. The earlier 1,000-request plan is superseded.

Advance to a total of 200 only if the prespecified paired condition comparison is statistically significant. Use a two-sided 5% test, preserving whole-run dependence, with correction for the two workload comparisons. Treat the next 100 as confirmation data. Otherwise stop at 100 and narrow the conclusion where uncertainty is unresolved. A stable point estimate or non-significant test does not establish equivalence. At 100 and 200 independent requests, a distribution-free two-sided 95% population p99 interval still has an unbounded upper endpoint.

An exact binomial order-statistic calculation illustrates the limitation even before correlation. For 1,000 independent samples from a continuous distribution, a conservative interval for population p99 spans the 983rd through 997th sorted observations, with about 97.6% coverage. For a single 200-request block, the corresponding upper endpoint is unbounded at this confidence level. Therefore five 200-request blocks do not each provide a precise p99 estimate. Pooling, repeated starts and dependence-aware uncertainty need separate consideration. Convert the rank interval into milliseconds only after measuring the distribution. Reproduce this illustration with `python scripts/quantile_precision.py`.

| Acceptance evidence | Current status | Freeze requirement |
| --- | --- | --- |
| Known deadline outcomes | Regression coverage exists | Every tested release, invalid response, overwrite, expired action and boundary matches the independent expected result |
| Input provenance and quality | Pinned robot dataset and real-observation preparation verified | Reproducible input order, model revision, camera mapping and label/action validity checks |
| Real GPU path | Both engine hooks passed real inference and diagnostic CUDA-completion checks; the 100-request pilot records conditional monitor comparisons. See [phase 4 progress](phase4-validation-20261219.md) | Approved real inputs traverse the actual model and consumer with complete valid records |
| Delay recovery accuracy | 100 CPU delay references and two host-to-trace mappings recorded | Empirical calibration establishes uncertainty and identifies residual bias |
| CPU attribution | Diagnostic CUDA completion and sampled CPU stacks recorded; runnable versus blocking unresolved | Accepted traces explain consequential tails and separate application work from apparatus |
| Instrumentation effects | Combined-source 100-request on/off pilot recorded; individual sources remain untested | Paired evidence establishes whether monitoring changes conclusions |
| Repeatability | Ten paired fresh starts per condition recorded; tail precision remains unresolved | Independent starts support the same effect direction and stated uncertainty |
| Error budget | Approved soft targets, unmeasured | Report actual deviations and demonstrate that remaining uncertainty does not undermine the claimed effect |
| Run completeness | Explicit flags and regression coverage exist | Missing requests or ticks never disappear from denominators. Incomplete cells cannot enter headline comparisons |
| Reproduction | Raw functional checks, pilot, figures, protocols and exact commands are retained in the Phase 4 results bundle | Review and commit the final implementation, pin dependencies and configurations, retain raw data and exact commands |

Freeze when correctness checks pass, real GPU integration and the selected inference boundary succeed, and accepted evidence supports the intended effect with stated uncertainty. Identify which evidence establishes isolated behavior and which estimates are conditional on observed contention. If a soft target is exceeded but the conclusion survives independent repeats and sensitivity analysis, document the deviation and its justification. Reopen engineering only for a demonstrated validity failure or a changed workload requirement. Do not require a language rewrite, kernel change or additional optimization to satisfy a numerical target mechanically.

The priority order is real GPU functionality, independent outcome checks, isolated observer controls, representative repeated inference, intentional paired load, then the final intervention decision and version freeze. Long campaigns and further engineering depend on what those checks reveal.

The current implementation and coordinated validation status are in [phase4-validation-20261219.md](phase4-validation-20261219.md). The selected engine interval and retained application deadline score are separate; neither may silently stand in for the other.
