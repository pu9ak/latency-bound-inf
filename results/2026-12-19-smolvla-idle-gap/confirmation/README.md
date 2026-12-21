# Issue 4: independent 100-request confirmation

This diagnostic tests the historical synthetic input profile: three 256 × 256 RGB observations, six state values and the original task. It does not replace the approved real SO-100 research workload. The checkpoint is pinned to an offline snapshot. Both cadence arms receive identical inputs and RNG seeds.

![Inference table](figures/inference-table.png)

| Platform clock policy | Median difference, 1 Hz minus back-to-back | Exact paired p | Holm-adjusted p | Confirmation permitted |
| --- | ---: | ---: | ---: | --- |
| default | +78.422 ms | 0.00195 | 0.00391 | Stop: 200 total per condition |
| pinned | +0.981 ms | 0.52344 | 0.52344 | Stop: 200 total per condition |

The contrast was specified before measurement because the historical observation compared median latency at 1 Hz with back-to-back inference. Whole-block label exchange preserves within-start dependence. Holm correction covers both clock-policy contrasts. p95/p99 and maxima are secondary descriptive outcomes.

![Engine distributions](figures/engine-distributions.png)

![Submission clocks](figures/clock-at-submit.png)

| Clock policy | Cadence | Client-process CPU p99 (ms) | Worker-thread CPU p99 (ms) | GPU clock at send median (MHz) |
| --- | --- | ---: | ---: | ---: |
| default | back-to-back | 248.283 | 183.128 | 1386.0 |
| default | one-hz | 323.492 | 261.265 | 841.5 |
| pinned | back-to-back | 206.117 | 180.977 | 1386.0 |
| pinned | one-hz | 211.837 | 187.685 | 1386.0 |

Paired output arrays match exactly in 200/200 input pairs. Largest absolute action difference is 0. Full measured 50 × 6 arrays are retained in raw records.

## Interpretation limits

- The pinning command changes CPU, GPU and EMC clocks together. The test can establish a platform-clock effect, not a GPU-only mechanism.
- CPU0 frequency is a proxy, not a measurement of the policy worker core.
- The original historical SmolVLA logs have no clock samples. Current controlled evidence cannot prove those past hardware states.
- Fixed reference monitoring is present in both cadence arms. It is not certified observation-free.
- These diagnostic cadences do not implement the robot action queue. A 1-second cutoff is diagnostic; back-to-back calls have no application deadline.
- Default and pinned treatments use recorded actual settings. Clock restoration is checked against all captured clock policies and CPU idle settings.
- Complete inference timestamps and failures are retained. Profiling is absent from these measured blocks.

## Raw evidence and reproduction

- [Protocol and randomized order](protocol.json)
- [Raw paired blocks, action arrays and logs](runs/)
- [Per-request metrics CSV](request-metrics.csv)
- [Statistics and independent-start summaries](analysis.json)
- [Continuous GPU utilization and clocks](reference-gpu.jsonl)
- [GPU process reference](reference-processes.jsonl)
- [20-second preflight](preflight.json)
- [Clock commands and actual states](clock-commands.jsonl)
- [Final restoration and completeness](progress.json)
- [Functional clock control](../functional-clock-control.json)
- [Reporter/sweep regressions](../report-sweep-regression.txt)
- [Collector](run_block.py) and [bounded orchestration](run_campaign.py)

From the repository root, with this bundle at results/2026-12-19-smolvla-idle-gap:

```sh
uv run python results/2026-12-19-smolvla-idle-gap/analyse.py
uv run python results/2026-12-19-smolvla-idle-gap/render.py
```

Do not replay run_campaign.py into this saved folder. Use a new output root, a fresh GPU lease, a verified clock backup and the recorded LeRobot environment. The exact loader uses the frozen harness path in the protocol. Native inputs, precision and full policy configuration are saved per block.

The initial functional attempt failed before model loading because the config loader received a string rather than Path. Its log is preserved under attempts. It contributes no inference requests. The corrected functional smoke is separate from all measured percentiles.
