# Controlled GPU sharing: campaign preparation

Status: prepared protocol; no collection started. This workstation is Thor.
A separate Codex session reserved the GPU at 11:53 EST for up to 45 minutes
for issue #4 idle-gap diagnostics. Do not overlap that campaign. CPU
interference (#36) is deferred.

## Candidate and scope

Use the frozen candidate recorded in commit `b1bc160989d02383919a5c31e5dccf65076a6b86`.
Its timed runtime is `dd0bb9f4013e3a59cfc6c39e3efef898be859fc0`, with reporting
fixes at `2ec20cb`. The current checkout lacks some frozen completion-hook and
reporting changes. Do not substitute this checkout for that candidate silently.
Use a separate checkout and record its exact revision and any patch.

Start with Stack A and time-slicing: one measured Gemma satellite tenant alone,
then two identical measured tenants sharing the device. This avoids interpreting
reduced MPS capacity as interference. A later MPS comparison must also include
a partition-alone control. Robot comparisons remain subsequent work.

## Fixed conditions

- Retain T = 20 s and D = 20 s from scheduled release for each tenant.
- Use the same ordered real satellite inputs in matched conditions.
- Pin model/projector hashes, server build and engine-hook patch, input hashes,
  precision, native dependencies, verified SM count, and clock/power policy.
- Explicitly set `harness.monitors = []` in every configuration.
- Retain identical fixed reference streams: GPU use and clocks every 100 ms;
  GPU memory holders every 1 s. Preserve buffered CPU meters.
- Keep profilers and additional counters in separate diagnostic captures.
- Warm up each engine before the common first-release barrier. Preserve warmup
  counts and startup time separately from measured requests.
- Score both shared tenants independently. Record actual overlap; simultaneous
  scheduled releases alone do not demonstrate overlapping GPU execution.

## Sample and analysis

Use ten independent paired starts, ten scheduled requests per tenant per arm.
Each tenant therefore has 100 scheduled requests in the shared condition.
The baseline has 100 scheduled requests. Missing, invalid, late and overwritten
requests remain in outcome denominators; do not replace them silently.

Randomize alone/shared order within each pair with seed 20261219. Save the
generated order before collection. Preserve matched input identity across arms.

Primary contrast: shared minus alone p99 engine interval for tenant 0, using
linear quantiles. Test by exchanging entire arm labels within paired starts,
enumerating all 1,024 assignments, two-sided alpha 0.05. This first campaign
has one primary hypothesis. Keep tenant 1, medians, p95, p99-minus-median,
application intervals, deadline counts and clock behavior as secondary results.
Do not treat the two correlated shared tenants as independent repeats.

Only a significant primary comparison permits 100 additional requests per
condition as independent confirmation. Freeze the confirmation analysis before
collection. Do not extend solely because a confidence interval is wide.
Non-significance does not establish equivalence. Report p99 precision limits.
Do not make an engine-latency comparison if required engine hooks or outcomes
are missing. Publish the failed comparison and all attempts instead.

## Launch requirements

1. Use the local Thor after the issue #4 reservation ends and a fresh handoff is recorded.
2. Use a fresh artifact root, coordination-file hash, lease expiry and port set.
3. Verify actual GPU memory holders and quiet-load readings before launch.
4. Generate concrete configurations against the frozen candidate on that host.
5. Verify both tenants support valid engine hooks and common-barrier release.
6. Run a bounded functional smoke check and independently audit its outcomes.
7. Launch with the revocation guard from the frozen bundle, adapted to the new
   coordination file and lease. Do not reuse the original campaign launcher.
8. Preserve every attempt, process/clock reference stream, manifest and command.
9. Stop on lease revocation, expiry or undeclared activity; clean only owned jobs.
10. Audit counts, overlap, valid outputs and cleanup before computing comparisons.

Unexpected activity invalidates isolated attribution. Retain affected attempts
with the exclusion reason; do not exclude according to the observed effect.

The two arms require about 66.7 minutes of scheduled release intervals before
warmup, model loading, quiet checks and cleanup. The shared arm executes two
tenants concurrently. Establish the access window before launching.

## Preparation observations

The user confirmed this session already runs on Thor. Local checks returned
`hostname = thor`, `aarch64`, and NVIDIA Thor. The frozen worktree is
`/home/pulak/Desktop/latency-bound-inf-phase4` on `codex/phase4-validation`,
at `b1bc160`. Use that candidate without altering the other session's work.
The coordination file and GPU_STATUS_CODEX.md identify the active issue #4
reservation. An instantaneous 0% GPU reading does not cancel that reservation.
No inference or clock change was started by this session.

Reference: [final freeze decision](https://github.com/pu9ak/latency-bound-inf/blob/b1bc160989d02383919a5c31e5dccf65076a6b86/control-folder/notes/harness-readiness.md).
