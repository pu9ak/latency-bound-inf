<!-- Draft results comment for issue #11. Do not post until the commit is pushed
     and the Thor check below is done. Replace each <LINK: ...> with a permanent link. -->

**Decision:** Keep the issue open

The controller measures the total GPU load before each cell. The unit tests show both expected outcomes. The check on the Thor is not done yet.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the GPU load at or below the limit. Make sure that the run starts. If the run includes a co-runner, make sure that it starts after the GPU load check. | Fake `nvidia-smi` gives 10 % load. The limit is 10 %. Verdict is `pass`. The order of events is `preflight pass`, `co-runner start`, `co-runner stop`. With 60 % load for the first attempt and 5 % after it, the verdicts are `busy`, `pass` and the cell runs (`test_busy_then_quiet_within_the_wait_runs_the_cell` PASSED). All 3 of 3 scheduled frames have the outcome `ok`. The last preflight sample comes before the first `t_send`. Test: `test_load_at_the_limit_starts_the_run_after_the_check` PASSED. | <LINK: harness/tests/test_preflight.py at the pushed commit> | Do one run on the Thor with the real `nvidia-smi`. Record `manifest.json` → `preflight`. The SSH connection to `jetson-thor` timed out on 2026-11-30. |
| Set the GPU load above the limit. Make sure that the run stops before the first frame. Make sure that the message shows the measured load and the limit. | Fake `nvidia-smi` gives 37 % load. The limit is 10 %. Verdict is `busy`. The co-runner does not start. `frames_emitted` is 0, `records.jsonl` is empty and the manifest has `"skipped": "gpu_busy"`. The controller exits with status 1 and this message: `1 cell(s) skipped, GPU busy: gate1-T1: GPU load peak 37% over 1 s (mean 37.0%, 17 of 17 samples above the limit); limit 10%; gave up after preflight_wait_s = 3 s`. Tests: `test_load_over_the_limit_skips_the_cell_before_the_first_frame` and `test_busy_for_the_whole_wait_skips_the_cell_and_runs_the_next` PASSED. | <LINK: harness/tests/test_preflight.py at the pushed commit> | Do one run on the Thor with a load above the limit, for example during a labmate job. |

**Tested revision:** <LINK: the last commit on branch claude/gpu-load-preflight-21966d> (local, not pushed yet). The preflight is in c9423a6 and 9dae78c. The in-run check is in ec5c3ad. The wait and the skip are in the last commit. There are no changes that are not in the commit.

**Run conditions:**

- The check runs in `harness/controller.py` `run_cell`. It runs before `tegrastats`, `gpu_util.csv`, the MPS daemon, the background tenants (`harness/tenancy.py`) and the measured tenant. Both the alone path and the multi-tenant path go through `run_cell`.
- Source: `nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms=100`. This is the same source as `gpu_util.csv`. The value is the total load for the GPU. The Thor has no per-process GPU load.
- Settings in `[harness]`: `gpu_load_limit_pct = 10.0`, `preflight_window_s = 20.0` (`configs/stack_a.toml`, `configs/space_multitenancy*.toml`). The check compares the peak sample with the limit. The window is longer than the period of `run_formal_robotwin.py` (a burst of about 1 s every about 14 s). The window and the limit are not calibrated on the Thor yet.
- `manifest.json` → `preflight` has the limit, the window, the wait, and `attempts`: one entry for each check, with its raw samples (`t`, `gpu_util_pct` as printed) and its verdict. It has no statistics.
- Wait and skip: while the GPU is busy, the controller checks again (a new window, a 10 s pause between) for up to `preflight_wait_s` (600 s in the Thor configs; 0 by default). It does not start a new attempt if the cell would then not finish before `--max-minutes` (`test_max_minutes_cuts_the_wait_short` PASSED). If the GPU stays busy, the controller skips the cell and starts the next cell. At the end it lists the skipped cells and exits with status 1.
- The skip goes a little beyond the words of the issue. The issue says "stop before the first frame". Each skipped cell stops before its first frame, but the run continues with the next cell.
- `harness.collect` leaves out skipped cells and lists them, so a skipped cell is never a cell with 0 frames in `results/` (`test_a_skipped_cell_is_left_out_not_counted_as_empty` PASSED). `harness.compare` reads only the collected folder.
- If `nvidia-smi` is missing, or prints no numbers, the check fails for a real engine and the whole run stops at once, with no wait and no skip. The verdict is `unmeasured` only for the `dummy` engine. Tests: `test_no_nvidia_smi_with_a_real_engine_stops_the_whole_run_at_once` and `test_unreadable_load_stops_the_run` PASSED.
- Extra check after the run (not an expected outcome of this issue): `harness.report` compares the `gpu_util.csv` samples between our own requests with the preflight limit. It skips samples less than 200 ms after a request ends. The verdict is `clean`, `contaminated` or `not applicable` (other tenants or a co-runner). The report calculates it and stores nothing. Tests in `harness/tests/test_report.py` PASSED.
- Local test run (macOS) at the last commit: 73 passed, 1 failed. The failed test is `test_sleep_until_wakes_on_time_after_a_long_wait`, which fails on macOS because of timer jitter (CLAUDE.md). It also fails on the base branch.

**Thor output:** Not available. `ssh jetson-thor` gave `connect to host 100.64.123.2 port 22: Operation timed out` two times on 2026-11-30.

**Reproduce:**

```bash
uv run pytest -v harness/tests/test_preflight.py
```

On the Thor:

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells q-n1-alone
```

## Thor checks still needed

Do these checks on the Thor at the pushed commit. Before each check, record `nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv` and `nvpmodel -q`.

1. Calibrate the limit. Record one minute of idle samples on a quiet GPU:

```bash
timeout 60 nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -lms=100 > /data/projects/rohan/runs/idle-gpu-util-$(date +%Y%m%d-%H%M%S).txt
```

2. Do one preflight that passes:

```bash
uv run python -c "from harness.preflight import check_gpu_load as c; a = c(10.0, 20.0, allow_unmeasured=False); print(a.verdict, max(a.loads()), len(a.samples))"
```

3. Force a failure. Start a 60 s matmul loop in the lerobot env, then start a cell while the loop runs:

```bash
/data/projects/pulak/envs/lerobot/bin/python -c "import torch, time; a = torch.randn(8192, 8192, device='cuda'); end = time.time() + 60
while time.time() < end: a @ a; torch.cuda.synchronize()" &
```

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells q-n1-alone
```

While the loop runs, make sure that the controller prints `preflight busy` with the peak load and the limit, and sends no frame. With `preflight_wait_s = 600`, the cell starts after the loop ends. To see a skip, run the loop for longer than 600 s, or set `preflight_wait_s = 0` in a copy of the config. Then make sure that the exit status is 1.

4. Do one short alone cell (60 frames at T = 6 s), then read the in-run verdict in `gpu_load_between_requests`:

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells q-n1-alone
```

```bash
uv run python -m harness.report /data/projects/rohan/runs/space-multitenancy-v1/q-n1-alone-<timestamp>
```

5. Check wait and skip across two cells. Start a short GPU load (the matmul loop from check 3, with `time.time() + 60`). Then run two cells:

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells q-n1-alone q3-n1-alone
```

Make sure that the first cell waits until the load ends and then runs, or is skipped. Make sure that the second cell runs after the load ends. Look at `preflight.attempts` in each manifest.

Note: use `space_multitenancy.toml` for checks 3 to 5. An alone cell in `stack_a.toml` or `gate1.toml` (no `[tenancy]` section) stops in `Tenants.describe()` after the preflight. This problem is already on the `deadline-harness` branch.
