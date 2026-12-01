<!-- Draft results comment for issue #11. Do not post until the commit is pushed
     and the Thor check below is done. Replace each <LINK: ...> with a permanent link. -->

**Decision:** Keep the issue open

The controller measures the total GPU load before each cell. The unit tests show both expected outcomes. The check on the Thor is not done yet.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the GPU load at or below the limit. Make sure that the run starts. If the run includes a co-runner, make sure that it starts after the GPU load check. | Fake `nvidia-smi` gives 10 % load. The limit is 10 %. Verdict is `pass`. The order of events is `preflight`, `co-runner start`, `co-runner stop`. All 3 of 3 scheduled frames have the outcome `ok`. The last preflight sample comes before the first `t_send`. Test: `test_load_at_the_limit_starts_the_run_after_the_check` PASSED. | <LINK: harness/tests/test_preflight.py at the pushed commit> | Do one run on the Thor with the real `nvidia-smi`. Record `manifest.json` → `preflight`. The SSH connection to `jetson-thor` timed out on 2026-11-30. |
| Set the GPU load above the limit. Make sure that the run stops before the first frame. Make sure that the message shows the measured load and the limit. | Fake `nvidia-smi` gives 37 % load. The limit is 10 %. Verdict is `fail`. The co-runner does not start. `frames_emitted` is 0 and `records.jsonl` is empty. The controller stops with this message: `stopping before gate1-T1's first frame: GPU load peak 37% over 1 s (mean 37.0%, 17 of 17 samples above the limit); limit 10%`. Tests: `test_load_over_the_limit_stops_before_the_first_frame` and `test_main_exits_with_the_load_and_the_limit` PASSED. | <LINK: harness/tests/test_preflight.py at the pushed commit> | Do one run on the Thor with a load above the limit, for example during a labmate job. |

**Tested revision:** <LINK: commit c9423a6 on branch claude/gpu-load-preflight-21966d> (local, not pushed yet). There are no changes that are not in the commit.

**Run conditions:**

- The check runs in `harness/controller.py` `run_cell`. It runs before `tegrastats`, `gpu_util.csv`, the MPS daemon, the background tenants (`harness/tenancy.py`) and the measured tenant. Both the alone path and the multi-tenant path go through `run_cell`.
- Source: `nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms=100`. This is the same source as `gpu_util.csv`. The value is the total load for the GPU. The Thor has no per-process GPU load.
- Settings in `[harness]`: `gpu_load_limit_pct = 10.0`, `preflight_window_s = 10.0` (`configs/stack_a.toml`, `configs/space_multitenancy*.toml`). The check compares the peak sample with the limit.
- `manifest.json` → `preflight` has the raw samples (`t`, `gpu_util_pct` as printed), the limit, the window and the verdict. It has no statistics.
- On a machine without `nvidia-smi`, the verdict is `unmeasured` and the cell runs.
- Local test run (macOS): 66 passed, 1 failed. The failed test is `test_sleep_until_wakes_on_time_after_a_long_wait`, which is a known macOS timer failure (CLAUDE.md).

**Thor output:** Not available. `ssh jetson-thor` gave `connect to host 100.64.123.2 port 22: Operation timed out` two times on 2026-11-30.

**Reproduce:**

```bash
uv run pytest -v harness/tests/test_preflight.py
```

On the Thor:

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells q-n1-alone
```
