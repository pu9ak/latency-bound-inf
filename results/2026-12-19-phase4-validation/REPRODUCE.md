# Reproduce the analysis

The timed harness revision is `dd0bb9f4013e3a59cfc6c39e3efef898be859fc0`.
The private native server base, patch and hashes are in
`../../patches/llama-server-engine-boundary/source.json` from this bundle's
repository root. Later collector/summary fixes do not change the timed path.

## Offline: no GPU required

From the repository root, use the recorded Python dependencies or `uv sync`.
Run these commands against a copy of the bundle if retaining its published
artifact hashes is important; reports are derived outputs.

```sh
uv run python results/2026-12-19-phase4-validation/analyse_pilot.py
uv run python results/2026-12-19-phase4-validation/render_results.py
uv run python results/2026-12-19-phase4-validation/audit_pilot_outcomes.py
uv run python results/2026-12-19-phase4-validation/prior-functional/audit.py
```

The primary analysis reads exactly the 40 completed eligible cells selected in
`pilot/progress.json`, their records and their matching CPU sidecars. It uses
bundle-relative paths, while preserving original absolute paths in raw files.
`pilot/attempt-1` retains the interrupted state and the original sidecars.
Three quarantined cells remain under `pilot/runs` and are not selected. Do not
glob all raw cells together for the headline comparison.

`analyse_pilot.py` computes linear p50/p95/p99, maxima and p99-minus-median. Its
primary test exchanges the on/off labels for whole paired starts, enumerates
all 1,024 assignments, and corrects the two workload p-values with Holm's
method. It does not test CPU-counter differences as an extension gate.
The 100-request results do not prove equivalence or population p99 precision.

The independent dispatch oracle uses nominal scheduled tick cutoffs for action
installation. Actual dispatch lateness is a separate outcome. For example,
B pair 0/on tick 233 wakes after a new chunk arrives, but that chunk arrived
after the tick's nominal cutoff. The existing command remains eligible; the
late chunk starts replacing subsequent future slots. Using wake time as the
installation cutoff would incorrectly report an oracle mismatch.

## Diagnostic traces

The `.nsys-rep` files retain raw captures. Derived SQLite exports are omitted
from Git. Export them with the recorded Nsight Systems version, for example:

```sh
nsys export --type sqlite --output results/2026-12-19-phase4-validation/robot-boundary-buffered.sqlite results/2026-12-19-phase4-validation/robot-boundary-buffered.nsys-rep
nsys export --type sqlite --output results/2026-12-19-phase4-validation/satellite-boundary.sqlite results/2026-12-19-phase4-validation/satellite-boundary.nsys-rep
uv run python results/2026-12-19-phase4-validation/audit_trace.py
uv run python results/2026-12-19-phase4-validation/audit_satellite_trace.py
uv run python results/2026-12-19-phase4-validation/make_cpu_flames.py
```

These captures validate completion hooks and expose partial sampled stacks.
They do not supply unprofiled p99 values. Every sampled stack contains an
incomplete frame. Satellite native-server CPU sampling has zero coverage;
its 49-sample flame graph is explicitly the Python client. The raw initial
robot capture is retained as an invalid profiling attempt; use the corrected
`robot-boundary-buffered` capture for the completion check.

## Repeat live collection on Thor

Obtain a fresh GPU handoff first. Verify actual memory holders and clock
settings. Preserve the approved workloads, input order, 20-second satellite
cadence and fixed reference monitoring in both arms. The environment and raw
commands are in `pilot/metadata*.json`, `pilot/progress.json` and the per-cell
configuration files. Robot data revision is recorded in each manifest.
`input-checkpoint-fingerprints.json` records post-collection input hashes and
the sole offline SmolVLA snapshot; its configuration used an unversioned name.

Do not run campaign.py or resume_campaign.py in this existing bundle. Their
output locations and leases identify the original machine and attempts.
Prepare a fresh artifact root and fresh configurations, set explicit dataset
and checkpoint revisions, and acquire a new coordination-file lease. Run
`run_pilot_cell.py` with one prepared configuration to reproduce an individual
cell. The exact interpreter, PYTHONPATH and command are retained per cell.
The original campaign lacked the new revocation guard; use the guarded
lifecycle for any repeat. A failed or interrupted attempt remains evidence,
not a successful zero-latency request or a reason to silently drop records.

No extension to 200 was launched: neither Holm-adjusted comparison passed the
prespecified gate. Any future campaign requires its own protocol.
