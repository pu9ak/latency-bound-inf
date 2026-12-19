# Phase 4 validation, 19 December 2026

Both corrected significance tests stop at 100: satellite p = 1.0, robot p = 0.09375. No confirmation extension was launched.

The 100-request pilot and completion checks are recorded in
[the results bundle](../../results/2026-12-19-phase4-validation/README.md).
This is a completed pilot, not a full harness freeze. The remaining acceptance
checks below prevent a stronger claim.

## Measurement boundary

The measured runtime is harness commit `dd0bb9f`, with the private native
server source and executable hashes recorded in the bundle. Python test and
reporting corrections made afterwards do not change the measured runtime.

The engine interval runs from decoded input submission through complete
host-visible model output. A includes model preprocessing, vision encoding,
server queue residence and generation. HTTP, JSON, base64 and PNG decoding
precede A's hook. Earlier chat templating also precedes it. B includes worker
queueing, policy preprocessing, prediction and CPU action conversion.

The application interval and absolute deadline remain separate. They run
from scheduled release through validation and usable installation. A short
engine interval cannot erase a late release or installation. An unmodified
HTTP server has no native engine interval; it remains unknown.

## Independent checks

| Check | Result | Evidence |
| --- | --- | --- |
| Earlier real robot integration | Five valid 50-action chunks and 150 commands | Functional bundle and independent dispatch oracle |
| Earlier fault injection | Delayed and non-finite chunks rejected; 52 empty ticks retained; recovery observed | Original functional records |
| New real satellite hook | Four valid labels, ordered native events and process CPU counters | `satellite-qualification.json` |
| Known CPU delay reference | 100 injected-delay trials; maximum call/return padding 13.814 microseconds | `delay-reference.json` |
| Robot output completion | Five diagnostic predictions; linked GPU work completes before CPU-ready | `trace-audit.json` |
| Satellite output completion | Two diagnostic predictions; 3,887 linked GPU events per prediction within the engine boundary | `satellite-trace-audit.json` |
| Host-to-trace clock mapping | Bracket widths 20.407 microseconds for B and 21.705 microseconds for A | Both trace audits |
| Pilot command selection | All 5,500 dispatch decisions match nominal cutoffs, source order and action horizon | `pilot-outcome-audit.json` |
| Regression tests before reporting changes | 336 passed | `full-harness-tests-fixed.txt` |
| Reporting and collector regressions afterwards | 47 passed; counts overlap the full suite | `reporting-regression.txt` |

Call/return padding includes real code and scheduling; it is not pure clock
error. Trace mapping bounds do not establish total device timestamp accuracy.
Profiled timings never enter the unprofiled performance percentiles.

The first robot diagnostic incorrectly stopped the profiler inside a live
prediction. It introduced a large artificial stall. Its raw capture remains
available but is excluded from performance. The corrected capture buffers
records and stops profiling after the consumer finishes.

## Pilot and exclusions

The original target remains 100 inference requests per workload and condition,
across ten paired fresh-process starts. All optional monitors are enabled in
one arm and disabled in the other. Fixed CPU meters and external reference
monitoring run in both. The primary engine p99 comparison uses whole-run label
randomization and Holm correction across the two workloads. The next 100
requests are permitted only after the agreed significance gate; they would
form a separate confirmation set.

B includes ten priming predictions and ninety refills per condition. Only the
refills have scored queue deadlines. Each condition has 2,750 control ticks.
The diffusion RNG was not explicitly fixed. Paired observations match, but
identical policy trajectories are not guaranteed.

A contains five paired starts from the initial observed-background window and
five after the renewed handoff. Inputs and background conditions differ between
windows. Their difference cannot establish a causal contention effect.

The original runner continued after GPU ownership changed. Three complete
cells, containing 30 observations, and an incomplete warmup were quarantined
by ownership and clock provenance before effects were inspected. The raw data
remain in the bundle. Replacement cells complete the initial sample target;
they do not constitute the optional extension to 200.

The resumed runner checks the shared coordination file every second. A changed
file or expired lease stops its own process group and preserves partial data.
It releases the GPU after collection. It never stops another user's workload.

## Engineering decision and remaining checks

Retain Python provisionally. Process CPU includes model runtime and active
polling. Its p99 cannot identify an independent harness tail by itself. B's
policy and harness share a process, and their counter intervals overlap.
Do not add their percentiles or compare these stacks as a language benchmark.

The pilot does not resolve every original Phase 4 acceptance criterion:

1. Isolate individual telemetry and logging sources. This pilot switches all
   four optional monitors together and retains fixed reference monitoring.
2. Collect a dedicated uncontended reference and controlled contention with
   comparable inputs and clocks. Observed background activity is not that test.
3. Resolve consequential runnable delay versus blocking if it changes the
   conclusion. Current scheduler samples label those states as unknown.
4. Establish the uncertainty needed for the claimed effect. Non-significance
   is not equivalence. At 100 or 200 independent samples, a distribution-free
   two-sided 95% population p99 interval has an unbounded upper endpoint.
5. Review every deadline-sensitive outcome and retain missing-result counts.
   Continue the independent consumer and interruption checks when scope changes.

The 20 ms effect, 2 ms apparatus p99 and 5 ms confidence half-width remain soft
research targets. They do not justify automatic language or kernel changes.
Keep issues #8 and #16 open. The user decides issue closure after review.
