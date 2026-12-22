# Issue review todo

The user closes issues manually. Keep the current acceptance criteria. Record evidence and the smallest remaining check. Do not request closure decisions.

| Issue | User decision | Remaining work | Evidence |
| --- | --- | --- | --- |
| [#4 — Latency attribution port](https://github.com/pu9ak/latency-bound-inf/issues/4) | All checks complete; user chose to keep open for review | No experiment remains for this issue. Final closure awaits user review. GPU-only causation and historical clock state remain explicitly unproven | [Port verification](results/2026-12-18-attribution-verification/README.md) and [800-request idle-gap experiment](results/2026-12-19-smolvla-idle-gap/README.md). Default-clock median slowdown confirms at 78.42 ms; fixed-clock residual does not confirm. |
| [#7 — Time outside the inference engine](https://github.com/pu9ak/latency-bound-inf/issues/7) | Keep open. User confirmed the remaining checks | Reconcile client, transport, server parsing, image processing and response costs. Verify vision-encoder accounting. Repeat with accepted isolated conditions and preserve the unexplained remainder. Reconcile any proposed primary-metric boundary with the current request path. | Existing issue comments contain diagnostic profiles and format comparisons. Shared-host results do not establish isolated performance. |
| [#8 — Logging and measurement overhead](https://github.com/pu9ak/latency-bound-inf/issues/8) | Leave current results for user decision; further sampler collection paused | Run paired source-off/source-on checks for each sampler and profiler under isolated and controlled-load conditions. Compare feeder delay, frame time, deadline misses and variation across repeats. Preserve raw records and reproduction commands. Investigate unusual results and mark unexplained effects as unknown. Record approved sources and sampling rates in DESIGN.md. Keep intrusive captures separate. | Logging is buffered and process polling no longer blocks the consumer. Regression tests verify the dependency change. Isolated overhead remains unverified. |
| [#9 — GPU profiling setup](https://github.com/pu9ak/latency-bound-inf/issues/9) | Keep open. User approved the remaining checks | Match typical, slow and overwritten frames to GPU work for both stacks. Reconcile queueing, transfers, synchronization, overlapping work and unexplained elapsed time. Measure tracing overhead with source-off/source-on comparisons linked to #8. Verify counters on compute-heavy and memory-heavy reference kernels, including unavailable counters and measurement scope. | Stack A diagnostic traces exist. Complete cross-stack accuracy, overhead and counter verification remain unproven. |
| [#15 — Feeder lateness and deadline misses](https://github.com/pu9ak/latency-bound-inf/issues/15) | Keep open. User approved the remaining checks | Link accepted results from #8. Report typical and worst wake-up delays under isolated and controlled load. Inspect delayed releases and near-deadline frames to establish whether lateness changes outcomes. If changing the feeder, compare before and after under matched conditions. | Scheduled releases now define deadlines. Regression tests expose the former false pass. Actual wake-up improvements and their effect on experimental outcomes remain unverified. |
| [#3 — Harness and visualizer integration](https://github.com/pu9ak/latency-bound-inf/issues/3) | Keep open. User approved the remaining integration work | Acceptance evidence is complete for integration; user review remains. GPU context-switch attribution stays under#9. | [Fresh integrated-controller capture](results/2026-12-21-integrated-controller-capture/README.md): schema1, matching UUID, three releases, one overwrite, exact marker mapping, Chromium opened successfully. Integrated suite:450 passing tests. Legacy runners remain for historical reproduction. |
| [#10 — Power and performance](https://github.com/pu9ak/latency-bound-inf/issues/10) | Keep open. User approved the remaining checks | Implement and verify requested power-mode changes. Restore and verify the original mode after success, failure and interruption. Compare matched runs at two modes. Report power, total energy, frame time, misses, input count and answer count together. Define measurement scope and mark energy per answer unavailable when there are no answers. | Named mode switching, restoration paths and whole-workload energy accounting are implemented; 359 harness tests pass. [Software evidence](results/2026-12-19-power-mode-support/README.md). Physical mode switching is blocked by unavailable nvpmodel permission and the lower-profile selection reserved for Pulak. No two-mode hardware result is claimed. |
| [#12 — GPU compute and memory bandwidth interference](https://github.com/pu9ak/latency-bound-inf/issues/12) | Keep open. User approved the remaining tasks | Characterize both loads with independent counters. Run matched baseline, compute-load and memory-load S6 comparisons with complete deadline counts. | Dedicated co-runners and [actual-controller interruption checks](results/2026-12-19-resource-loads/README.md) pass for both loads. Compute/memory interruption logs preserve 551/534 batches, exit 0, no surviving owned PIDs, unchanged clock policy. Functional timings are excluded from performance evidence. |
| [#14 — GPU partition size and frame time](https://github.com/pu9ak/latency-bound-inf/issues/14) | Keep open. User approved the remaining checks | Freeze model build, inputs, clocks and same-boot reference conditions. Pulak records predictions before independent repeats. Verify available SM configurations and unavailable cases. Repeat partition and time-slicing comparisons with complete deadline counts. Trace the largest repeatable difference and record unexplained causes. Preserve raw records and prediction errors. | Historical 12-SM S4 results exist. The prediction sheet is blank. The later build A/B changes inference time and cannot replace a matched partition experiment. |

The user intends to complete #19 through the active memory work. Do not add its remaining work to this deferred checklist or close it during this review. Frameglass issues #17 and #43 are excluded because they are already being worked on. Keep related visualizer work in that active effort.

#36 is active research work. Keep its CPU interference, scheduling and application-outcome experiments in the research plan rather than this deferred closure checklist.

#16 remains open as the harness umbrella tracker. The user approved updating its status to reflect implemented work and outstanding verification. Link #8 results, refresh stale gate descriptions, retain fixed-D deadline accounting and independent-repeat checks, and leave Frameglass verification with its active effort.

#20 remains open as the active experiment tracker. The user approved refreshing its status while preserving hypotheses and historical evidence. Link existing S1, S2 and S4 results as historical measurements. Qualify baselines by model build, SM count and run conditions. Add the approved SmolVLA queue workload and satellite cadence assumptions. Distinguish historical 60-frame pilots from the approved 100-request pilot. A significant paired comparison alone permits a separate 100-request confirmation set.

All currently open issues have been reviewed or explicitly excluded. No issue was approved for closure. Do not close a roadmap merely because one milestone is complete.


## Phase 4 pilot update

[Results, plots, raw records and reproduction](results/2026-12-19-phase4-validation/README.md)
record 100 requests per workload and monitor condition. The paired comparison
switches all four optional monitors together. It does not close the
individual-source requirement in #8 or establish an isolated baseline.

Keep #7, #8, #9, #15 and #16 open for review. The next checks are individual
source controls, dedicated baseline/controlled contention, and consequential
scheduler attribution. Preserve unresolved p99 precision. No issue closure is
authorized by this update. Frameglass remains with its existing owner.


## Phase 5–6 decision, 19 December 2026

The user requested final decisions assuming Phase 4 is accepted.
[The finalized engineering decision and freeze criteria](control-folder/notes/harness-readiness.md)
retain Python and the current architecture for controlled thesis experiments.
Use minimal fixed monitoring. Reopen engineering only for a demonstrated
validity failure, a conclusion-sensitive observer effect or a changed contract.
The decision does not establish a universal 2 ms overhead bound or resolve
population p99 precision. Preserve the open issue criteria and user closure
control. The next work is controlled research, with claim-specific checks.

## Evidence reuse,21 December2026

[Reconciliation and reproduction](results/2026-12-21-wrapup-reconciliation/README.md) incorporates the remote Frameglass merge without rewriting its research work. The integrated checkout passes450 tests. Existing A/B controller captures open in Chromium with matching UUIDs and request-kernel counts. Their original schema versions remain unrecorded. A new integrated-controller capture is being checked separately.

The profiler check was regenerated from eight original starts. The nsys difference is4.355ms against1417.194ms; it does not approve individual harness samplers. CPU follow-up outputs reproduce byte-for-byte. An independent oracle validates8250 nominal action dispatches. The background-observational campaign retains its scope and does not replace isolated controls.

Remaining hard prerequisites include uninterrupted GPU measurement windows, the existing power-mode permission requirement for#10, and Pulak's own pre-repeat numerical predictions for#14. Do not invent predictions, bypass permissions, relabel shared-host evidence, or close issues automatically.

## Profiling review,22 December2026

The user left the sampler study at its current results and moved to#9. The local15-minute monitor is stopped. [Frame-level review](results/2026-12-22-profiling-review/README.md) now connects observed median/slow frames, GPU unions and separate CPU counters for both stacks, plus the overwritten-request proof. Remaining#9 work is a matched same-controller tracing-off/on comparison and stronger attribution of unresolved elapsed intervals. No issue closure is authorized.

## Feeder review,22 December2026

[Issue15 decision evidence](results/2026-12-22-feeder-review/README.md): independent reconstruction of13200 dispatch ticks, zero source mismatches, zero empty ticks and zero misses across912 scored predictions. Loaded robot dispatch p99 remains4.434ms and maximum8.465ms with optional monitors off; timing is not deterministic. Recommendation: retain the feeder for the measured conditions. No feeder change or sampler restart is proposed. Idle-host, causal-monitor and hard real-time claims remain unestablished. User review controls closure.

## Power review,22 December2026

[Issue10 single-mode energy evidence](results/2026-12-22-power-review/README.md) now reports real power, energy, scored latency and complete counts across16 starts. Current unprivileged query reads120W/ID1; only application/restoration access is blocked. The load comparison is not a two-mode S8 result. Physical transitions and restoration remain unverified. No mode or permission change was attempted.
