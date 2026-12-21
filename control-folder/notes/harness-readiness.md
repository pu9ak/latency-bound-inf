# Phases 5–6: engineering decision and research readiness

Decision recorded 19 December 2026. The user requested completion of phases
5–6 assuming phase 4 is accepted. This document finalizes the engineering
choice and the stopping rule under that assumption. It does not replace the
[actual phase 4 evidence](phase4-validation-20261219.md) or claim that missing
measurements were collected.

**Decision: freeze the current harness architecture for the first controlled
thesis experiments. Retain Python, buffered request logging, absolute
deadlines, validated completion hooks and the robot action queue.**

Phases 5–6 are complete as engineering decisions and acceptance criteria.
Research claims still need their own controlled experiments. Issue acceptance
criteria remain unchanged, and the user retains the final closure decision.

## Phase 5 — Minimum engineering decision

The [pilot bundle](../../results/2026-12-19-phase4-validation/README.md)
contains the measurements, exclusions and exact commands. It records 100
requests per workload and monitor condition across ten paired starts.

| Evidence | Observation | Engineering implication |
| --- | --- | --- |
| Satellite application interval, optional monitors off | p99 2,030.282 ms against the 20,000 ms experimental cutoff; 0/100 misses | These conditions do not justify optimizing for the shortest possible latency |
| Robot application interval, optional monitors off | p99 298.891 ms; 0/90 refill misses and 0/2,750 empty ticks | Compare each refill with its actual buffer cutoff; 833.33 ms is only the initial refill budget |
| Robot elapsed time outside the policy worker | p99 2.257 ms off and 2.171 ms on | Near the soft 2 ms target; isolate consequential failures before changing architecture |
| Satellite Python process CPU | p99 7.568 ms off and 74.044 ms on | Optional telemetry has a substantial CPU cost; select fewer sources for primary measurements |
| Completion and consumer checks | Both GPU completion audits pass; all 5,500 pilot dispatch selections match the independent oracle | Retain the timing and queue semantics |
| Observer comparison | Holm-adjusted p = 1.0 for A and 0.09375 for B; no extension launched | Stop this pilot at 100; do not interpret non-significance as equivalence |

CPU execution counters include model runtime and active polling. B's policy
and harness share a process. Process CPU can exceed elapsed time because
threads execute concurrently. These counters do not isolate apparatus delay.
The outside-policy interval excludes observer effects inside the policy call.
Its small value does not prove total apparatus overhead is below 2 ms.

| Intervention | Classification and decision | Failure mode and evidence | Expected benefit | Cost | Falsifiable check or reopening trigger |
| --- | --- | --- | --- | --- | --- |
| Python orchestration | Required: retain as the frozen baseline | No demonstrated Python limitation changes an approved deadline result; outside-policy p99 is about 2.2 ms | Preserve the tested implementation and avoid introducing new timing semantics | Existing implementation | Reopen if an identified Python span changes deadline outcomes or conceals the effect being claimed |
| Deadline scoring and response validation | Required; implemented | Late wake-ups could move cutoffs; invalid responses could pass | Preserve absolute cutoffs and count missing or invalid outputs | Small; already incurred | Inject a delayed release or invalid reply and verify the independent expected outcome |
| Robot queue and source tracking | Required; implemented | Returned-chunk timing alone cannot reveal starvation or stale command selection | Count actual dispatches, expiration and source age | Moderate; already incurred | Reconstruct dispatch history independently; any source or horizon mismatch requires correction |
| Buffered request logging | Required: retain | Per-request file output can perturb the consumer; requests and dispatches are buffered | Preserve evidence while limiting synchronous work | Small; already incurred | Reopen if record loss occurs or a logging control changes the experimental conclusion |
| Telemetry configuration | Required: select a minimal fixed set | Optional monitors raise satellite Python CPU p99 markedly; elapsed effects remain uncertain | Remove known optional CPU work and simplify interpretation | Small configuration change | Use identical fixed reference monitoring in compared conditions; isolate a source if observer controls change the conclusion |
| Native C/Rust component | Conditional; do not implement now | No causal language bottleneck is established | Reduce a specific consequential span if one is found | Moderate to high | A matched replacement must reduce that span and preserve inputs, outputs, completion semantics and the research conclusion |
| CPU affinity | Conditional; leave unchanged now | Consequential migration or runnable delay is unproven | Reduce demonstrated scheduling interference | Low, plus configuration and topology checks | Matched pinned/unpinned trials must improve the identified delay or resolve an ambiguous verdict |
| Real-time scheduling | Unnecessary for the initial scope | No demonstrated priority limitation causes an approved deadline failure | Potential benefit only after a scheduler failure is established | Moderate; starvation risk requires verification | Reopen only when scheduler evidence explains a consequential failure and a controlled priority change fixes it |
| PREEMPT_RT | Unnecessary for the initial scope | No demonstrated kernel limitation requires a kernel change | Potential reduction in identified kernel scheduling delay | High | Simpler controls must first fail; a kernel comparison must change the affected conclusion |
| Fixed-size payload or compression change | Conditional; retain approved real inputs | Input-dependent application processing exists; the pilot did not test a compression optimization | Diagnose producer/codec costs if they affect the represented system | Low to moderate | Use pixel-identical inputs; retain quality and distinguish codec time from the selected engine interval |
| Transport replacement | Conditional; retain HTTP for A | About 120 ms median lies outside A's engine interval; individual frontend costs remain unresolved | Reduce serving costs only if consequential | Moderate | A matched transport comparison must affect a claimed result; keep full application timing alongside engine timing |

### Frozen measurement configuration

For the first controlled thesis comparisons, select `harness.monitors = []`
explicitly. Keep the pilot's fixed external reference streams and buffered CPU
meters identical in all arms: GPU utilization and clocks every 100 ms, and GPU
memory holders every 1 s. Preserve those sources and their rates in provenance.
This is a minimal continuation of the measured configuration, not a claim that
reference monitoring is free. Library defaults remain unchanged.

Keep Nsight Systems, Nsight Compute replay and additional counters in separate
diagnostic captures until their effects are evaluated. Telemetry streams can
write during collection; only request and dispatch records are buffered.
Never describe all observation as deferred file output.

Retain the [measurement contract](measurement-contract.md): decoded submission
to complete host-visible output is the engine interval. Scheduled release to
validated usable output remains the application interval and deadline origin.
A includes HTTP and image decoding in its application interval, outside its
native engine hook. Camera capture and AV1 decoding remain future interference
work in #36. Neither physical control safety nor capture-to-action latency is
validated by this replay.

## Phase 6 — Acceptance and scope of the freeze

Freeze the architecture and recorded configurations, rather than optimizing
until every tail disappears. The approved 20 ms effect, 2 ms apparatus p99 and
5 ms confidence half-width remain soft research targets. Current evidence does
not certify the last two targets or resolve a 20 ms p99 effect reliably.

| Acceptance criterion | Available evidence | Rule for an admissible research result |
| --- | --- | --- |
| Recover known injected delays | 100 CPU references; maximum call/return padding 13.814 microseconds; separate GPU completion checks | Preserve actual reference delays and residuals. Revalidate any changed timing path. Padding is not pure clock error or a bound on the whole application |
| Preserve deadline outcomes | Regression tests, delayed/invalid-reply checks, and the independent dispatch oracle | Score fixed scheduled cutoffs. Count errors, unanswered releases and empty ticks. Separate interrupted attempts and queue priming |
| Measure the intended effect | Per-request engine and application events are retained; existing pilot tests monitors rather than GPU sharing | Specify the primary contrast before collection. Compare controlled conditions and repeat independently. A GPU claim needs request-linked GPU evidence |
| Explain error-budget deviations | Outside-policy, feeder, CPU and deadline-sensitivity measurements are available | Report uncertainty relative to the claimed effect. Inspect near-cutoff frames. Do not correct raw timestamps by subtracting estimated overhead |
| Reproduce across starts | Ten paired starts per condition; raw records, configurations, hashes and software versions published | Preserve dependence and input identities. Check an independent repeat. A stable sample p99 is not a population precision guarantee |
| Establish instrumentation robustness | Combined-source pilot and separate diagnostic traces; no individual-source equivalence bound | Keep observation fixed. Use a reduced/off control when making a conclusion that monitoring could change. Do not infer equivalence from a non-significant test |
| Preserve complete evidence | 400 eligible records, 30 quarantined observations and failed-attempt evidence archived | Save every attempt. Never select or exclude runs according to whether they support the hypothesis |

The initial experiments can proceed with this frozen candidate under these
claim restrictions. A result is not admissible merely because the application
deadline is generous. The measurement must distinguish the particular effect
being asserted. If a small difference remains unresolved, report it as
inconclusive instead of expanding engineering automatically.

### Prioritized checklist

1. **Complete — freeze the software candidate.** Timed path:
   `dd0bb9f4013e3a59cfc6c39e3efef898be859fc0`. Reporting and scope-export fixes:
   `2ec20cb`. Published pilot evidence: `ce3f211`. This phase adds documentation,
   not a new inference runtime. Both standard regression and focused reporting
   checks are recorded in the bundle; their counts overlap.
2. **Required for each experiment — record its configuration.** Pin the native
   patch/build, model/checkpoint revision or hashes, dataset revision, input
   order, precision, verified SM allocation and actual clock policy. B's pilot
   used an unversioned checkpoint name; its sole offline snapshot and
   post-collection hashes are recorded. Pin it explicitly in future runs.
   Require valid engine hooks whenever reporting an engine interval.
3. **Required for each campaign — obtain controlled access.** Verify no
   undeclared GPU jobs, then start only the declared tenants. Record actual
   overlap, clock readings and cleanup. Use a revocable handoff and bounded
   lifecycle. The original unguarded launcher is not the frozen launch policy.
4. **Next research work — baseline versus controlled sharing.** Hold observation
   fixed and compare matched inputs. Score both tenants and preserve arrival
   periods separately from deadlines. Include a partition-alone control when
   interpreting an MPS sharing result. A steady slowdown and tail growth are
   separate outcomes. Keep the approved deadlines; do not shorten them to
   obtain misses.
5. **Conditional — investigate a consequential discrepancy.** Isolate the
   relevant monitor, CPU span or GPU stage only when it changes an intended
   conclusion or leaves that conclusion unresolved. Preserve a diagnostic
   capture separately from unprofiled distributions.

For initial comparisons, retain the user's sample policy: start at 100 requests
per condition across independent starts. Specify the primary tests and
multiplicity correction before the campaign. Proceed to 200 only through the
agreed significance gate; the next 100 form independent confirmation data.
Do not reuse the completed monitor test as a GPU-sharing significance test.
At 100 or 200, population p99 precision may remain unresolved. No automatic
extension is justified by a wide interval alone.

### Stopping and reopening rule

Stop general harness engineering now under the user's phase 4 acceptance
assumption. Keep Python and the current operating system. Begin controlled
research with the recorded candidate and the configuration rules above.

Reopen only the affected component when one of these occurs:

- An independent outcome check disagrees with the harness.
- A completion hook returns before usable output or GPU work finishes.
- Instrumentation changes the experimental conclusion or its uncertainty is
  large enough to prevent the intended claim.
- CPU execution, runnable delay or feeder behavior changes deadline outcomes
  or hides the effect being tested.
- A new workload, deadline, codec pipeline or asynchronous engine changes the
  measurement contract.

A large GPU inference tail that still leaves sufficient deadline slack is a
research observation. It does not itself require a harness rewrite. Conversely,
small deadline-miss rates do not validate a claim about a small latency effect.

The remaining source controls, GPU-tail attribution and controlled sharing
studies belong to their existing research/verification issues. Their acceptance
criteria are preserved. Do not close #7, #8, #9, #15 or the #16 roadmap as a
side effect of finalizing these two phases. Frameglass remains with its owner.
