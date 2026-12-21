# E4 pass completion and offline audit

Verified 2026-12-21T03:24:14.571231+00:00.

**The scheduled pass ended with gaps: 15/24 rows passed the original validator; nine remain blocked.** Final analysis was generated, actual clock policy matches the restored settings, and none of the captured owned process identities is still alive. Campaign service and supervisor exited.

Seven blocked rows have complete raw captures but failed Python/Nsight timestamp alignment: 72, 75, 82, 89, 90, 91 and 92. Two P0 rows (74 and 83) lost their serving connections during warmup, before a measured trace was created. Raw attempts and the original queue are preserved.

## Offline inspection without changing original acceptance

All seven timestamp-rejected captures passed the remaining original request-identity, PID, NVTX coverage and kernel-coverage checks when evaluated strictly within Nsight time. They can support kernel durations and within-trace comparisons. They cannot be joined to Python timestamps without a validated clock mapping. This gives **22/24 captures usable for that narrower scope**, not 22 original-protocol successes.

A separate post-hoc calibration derived one constant offset from the intersection of independent range-end brackets and checked the original range-start brackets as held-out validation. Rows **89, 90 and 91** passed that full audit. Rows 72, 75, 82 and 92 did not. These three supplementary audits are recorded separately; the original accepted count remains 15/24. No bracket widths or kernel matching windows were loosened, and raw input hashes were unchanged.

An offset cancels in a duration measured entirely in the trace: `(end + offset) - (start + offset) = end - start`. It does not cancel when subtracting a Python timestamp from a Nsight timestamp. A few microseconds can also matter when aligning short kernels, launches or scheduling gaps. Row 72 does not even admit one constant offset across the independent end-marker bounds.

| Condition | Planned | Original validator | Within-trace scope, including originals |
|---|---:|---:|---:|
| A0 | 3 | 2 | 3 |
| A1 | 3 | 2 | 3 |
| P0 | 3 | 0 | 1 |
| P1 | 3 | 0 | 3 |
| K24 | 3 | 3 | 3 |
| K28 | 3 | 2 | 3 |
| BC | 3 | 3 | 3 |
| BM | 3 | 3 | 3 |

Original accepted traces contain 115 request ranges and 1014265 matched kernel launches. This is a coverage audit, not evidence that counters resolve every kernel or identify per-process memory traffic. MPS per-client residency and device-counter scope retain their existing limits.

Offline results: `e4-revalidation/summary.json`; method and source hashes: `../source-control/offline-revalidation-method.json`; original analysis: `summary.json`, `kernel_matches.csv` and `kernel_pairs.csv`. No new GPU experiment was launched, no raw capture was overwritten, and the user-waived Gemma row 26 was not rerun. No final scientific takeaway is selected here.
