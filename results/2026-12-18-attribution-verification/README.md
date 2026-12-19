# Attribution port verification for issue #4

The reporter reproduces both historical reports and accounts for every stage in a saved mailbox cell. The controller produces one result per period in diagnostic sweeps.

These checks verify software and saved-record interpretation. They do not establish isolated performance or instrumentation overhead.

| Required outcome | Observation | Evidence |
| --- | --- | --- |
| Regenerate a mailbox report | 60 frames from ab-new-T5. Stage sums have zero residual. Tail and GPU/memory clock summaries are present. No recorded deadline misses | [Report output](command-output/reports.jsonl), [original records](../2026-12-10-build-ab-20sm/requests.csv), [original samples](../2026-12-10-build-ab-20sm/power.csv) |
| Run a controller period sweep | Two diagnostic sweeps each produced a six-release cell at 0.05 s and a four-release cell at 0.3 s | [Sweep output](command-output/sweeps.jsonl), [raw cells](raw/) |
| Preserve both old reports | Stack A has 100 requests, p50 1659.1 ms, p99 1669.6 ms, zero misses. SmolVLA has 20 requests, p50 289.2 ms, p99 305.6 ms, zero misses. Both match saved expectations | [Report output](command-output/reports.jsonl), [legacy fixtures](../../harness/tests/fixtures/), [expected results](../../harness/tests/test_report.py) |
| Examine the SmolVLA idle-gap clock explanation | Neither the original SmolVLA power log nor its fixture contains clock readings. The old report has no clock summary. A causal explanation remains unknown | [Fixture header](../../harness/tests/fixtures/b1-smolvla-latency-20261012-203731/power.csv), [report output](command-output/reports.jsonl) |

The mailbox reference is a historical recorded cell with T = D = 5 s, tenant zero, and arrival-to-reply timing. Its send clock is 315 MHz and median service clock is 1386 MHz. These values demonstrate timestamp matching. They cannot establish the cause of the older SmolVLA slowdown.

The diagnostic sweeps use 100 ms dummy sleeps and simulated idle GPU preflight. They run on a shared host without starting GPU inference. For both sweeps, T = D = 0.05 s has six misses in six releases, including two overwritten frames. T = D = 0.3 s has zero misses in four releases. Both use scheduled release through usable completion. The counts are functional observations, with no claim about achievable hardware timing. The second sweep also checks the initial wait after warmup.

The unchanged raw manifests identify e26b952-dirty because the verified working tree had not been committed. Harness source was then committed as 6084065429ff0c755e84cb365741e86862f71839. The full verification output records 261 passing tests. No harness source changed between that run and that commit.

Reproduce from the repository root.

```bash
PYTHONPATH="$PWD" .venv/bin/python results/2026-12-18-attribution-verification/verify.py
.venv/bin/python -m pytest harness/tests/test_report.py harness/tests/test_sweep.py -q
.venv/bin/python -m pytest -q --tb=short
```

Use the raw cells to inspect the recorded diagnostic outcomes. New executions will have different timestamps. The source test creates the simulated preflight tool. Its copy is preserved with each sweep configuration.

Issue closure remains the user's decision. The original clock explanation is unresolved. Source-on/source-off measurements and real inference validation remain tracked separately.
