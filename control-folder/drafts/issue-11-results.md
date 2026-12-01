<!-- Draft results comment for issue #11. Not posted. Post it after PR #21 merges,
     and change the commit links to the merged commit. -->

**Decision:** Close the issue after PR #21 merges

The controller measures the total GPU load before each cell. Unit tests and runs on the Thor show both expected outcomes.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the GPU load at or below the limit. Make sure that the run starts. If the run includes a co-runner, make sure that it starts after the GPU load check. | Thor, 2026-11-30, limit 10 %, window 20 s. Cell `chk-alone-b`: attempt 1 `busy` (200 samples, peak 97 %, matmul loop running), attempt 2 `pass` (190 samples, peak 2 %). The cell then sent 5 of 5 scheduled frames, 0 misses at D = T = 6 s. The S4 cells passed on the first attempt (peak 1 % to 3 %, 188 to 194 samples). Co-runner order: no co-runner on the Thor; unit test `test_load_at_the_limit_starts_the_run_after_the_check` PASSED (order `preflight pass`, `co-runner start`, `co-runner stop`). | `/data/projects/rohan/runs/pr-checks-20261130/chk-alone-b-20261130-202538/manifest.json` → `preflight.attempts`; [a7578a9](https://github.com/pu9ak/latency-bound-inf/commit/a7578a945ad9bab0cf662799f7998c6e7bc42d98) `harness/tests/test_preflight.py` | None |
| Set the GPU load above the limit. Make sure that the run stops before the first frame. Make sure that the message shows the measured load and the limit. | Thor, `preflight_wait_s = 60`, matmul loop for the full wait. Cell `chk-alone-a`: 2 attempts `busy`, 200 samples each, peak 97 %. `frames_emitted` = 0, `"skipped": "gpu_busy"`, `stopped_waiting` = `wait_s`. The controller printed the peak load and the 10 % limit, listed the skipped cell and exited with status 1. `harness.collect` left the cell out. With no `nvidia-smi` on `PATH` and the real engine, the run stopped before the first frame: `GPU load not measured: nvidia-smi not found on PATH; limit 10%`. | `/data/projects/rohan/runs/pr-checks-20261130/chk-alone-a-20261130-202448/manifest.json`, `.../chk-alone-a-20261130-202427/manifest.json` | None |

**Tested revision:** PR head [a7578a9](https://github.com/pu9ak/latency-bound-inf/commit/a7578a945ad9bab0cf662799f7998c6e7bc42d98). The Thor ran a local merge of PR #21 and PR #22 (5d0e127, not pushed), copied by rsync to `~/lbi-pr21-22`, because the Thor cannot reach GitHub. The check configs `configs/pr-checks.toml`, `pr-checks-wait30.toml` and `pr-checks-wait60.toml` exist only on the Thor. They set the runs directory, 5 frames per cell, and the wait.

**Run conditions:**

- Tenant: one measured tenant (Gemma 3 4B, llama-server in container `lbi-llama-server:v1`), timeslice sharing, T = 6 s, D = 6 s, time origin = the feeder clock start, 5 scheduled frames per cell.
- Power mode `120W` (`nvpmodel -q`). Clocks not pinned (no `jetson_clocks`). The GPU showed 12 SMs, not 20 (see the note below). These checks test the preflight logic, not latency, so the clock and SM state do not change the result.
- Load source: `nvidia-smi --query-gpu=utilization.gpu -lms=100`, total for the GPU.
- Load for the busy checks: a torch matmul loop (8192 × 8192) in the lerobot env.

**Limit calibration:** 60 s of samples on an idle GPU: 574 samples, peak 3 %, mean 0.09 %, 0 samples above 10 %. File: `/data/projects/rohan/runs/pr-checks-20261130/idle-gpu-util-60s.csv`.

**In-run check (extra, not an expected outcome):** `harness.report` → `gpu_load_between_requests`.

- Quiet cell `chk-alone-b`: 136 samples between requests, 0 above the limit, peak 2 %, verdict `clean`.
- Cell `chk-alone-a-20261130-202733`, with 1 s bursts started during the run: 133 samples, 22 above the limit, peak 98 %, verdict `contaminated`.
- The S4 cells gave "no samples between requests", because the frame time was longer than T and the requests did not stop.

**Known problems:**

- With no `nvidia-smi`, the Thor run printed a Python traceback after the message. The controller now exits with only the message and status 1 (`test_no_nvidia_smi_with_a_real_engine_stops_the_whole_run_at_once` PASSED); not rerun on the Thor.
- `test_sleep_until_wakes_on_time_after_a_long_wait` fails on the Thor (Linux), not only on macOS. It also fails on the base branch. This is a feeder timing problem for #15.

**Reproduce:**

```bash
uv run pytest -v harness/tests/test_preflight.py
```

On the Thor, with a copy of `configs/space_multitenancy.toml` that sets `preflight_wait_s = 60`, start the matmul loop, then:

```bash
uv run python -m harness.controller configs/pr-checks-wait60.toml --cells chk-alone-a chk-alone-b; echo "exit=$?"
```

```bash
uv run python -m harness.report /data/projects/rohan/runs/pr-checks-20261130/chk-alone-b-20261130-202538
```
