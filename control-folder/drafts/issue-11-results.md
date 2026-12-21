<!-- Draft results comment for issue #11. Not posted. PR #21 is merged (squash, 2dd42fc): post it now. -->

**Decision:** Close the issue

The controller measures the total GPU load before each cell. Unit tests and runs on the Thor show both expected outcomes.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the GPU load at or below the limit. Make sure that the run starts. If the run includes a co-runner, make sure that it starts after the GPU load check. | Thor, 2026-11-30, limit 10 %, window 20 s. Cell `chk-alone-b`: attempt 1 `busy` (200 samples, peak 97 %, matmul loop running), attempt 2 `pass` (190 samples, peak 2 %). The cell then sent 5 of 5 scheduled frames, 0 misses at D = T = 6 s. The S4 cells passed on the first attempt (peak 1 % to 3 %, 188 to 194 samples). Co-runner order: no co-runner on the Thor; unit test `test_load_at_the_limit_starts_the_run_after_the_check` PASSED (order `preflight pass`, `co-runner start`, `co-runner stop`). | [`chk-alone-b-20261130-202538.json`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/manifests/chk-alone-b-20261130-202538.json) → `preflight.attempts`; [a7578a9](https://github.com/pu9ak/latency-bound-inf/commit/a7578a945ad9bab0cf662799f7998c6e7bc42d98) `harness/tests/test_preflight.py` | None |
| Set the GPU load above the limit. Make sure that the run stops before the first frame. Make sure that the message shows the measured load and the limit. | Thor, `preflight_wait_s = 60`, matmul loop for the full wait. Cell `chk-alone-a`: 2 attempts `busy`, 200 samples each, peak 97 %. `frames_emitted` = 0, `"skipped": "gpu_busy"`, `stopped_waiting` = `wait_s`. The controller printed the peak load and the 10 % limit, listed the skipped cell and exited with status 1. `harness.collect` did not add the cell to `cells.csv`. With no `nvidia-smi` on `PATH` and the real engine, the run stopped before the first frame: `GPU load not measured: nvidia-smi not found on PATH; limit 10%`. | [`chk-alone-a-20261130-202448.json`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/manifests/chk-alone-a-20261130-202448.json), [`chk-alone-a-20261130-202427.json`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/manifests/chk-alone-a-20261130-202427.json) | None |

**Tested revision:** [5d0e127](https://github.com/pu9ak/latency-bound-inf/commit/5d0e127) (branch `thor-checks-20261130`). This commit merges PR #21 at `a7578a9` and PR #22 at `6d7987f`. The Thor cannot reach GitHub, so rsync copied the code to `~/lbi-pr21-22`. The copy has no `.git`, so `harness_commit` is empty in each manifest. The check configs are in [`check-configs/`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/check-configs). They set the runs directory, 5 frames per cell, and the wait.

Changes after the test, not run on the Thor:

- `51f3298`: without `nvidia-smi`, the controller exits with the message only, with no traceback.
- `d6efbda`: preflight samples go to `preflight.csv`, not the manifest. The exit status for a skipped cell is 3, not 1.
- `e02545a`: the in-run check skips 1.0 s after each request, not 0.2 s.

All three are in the squash merge [2dd42fc](https://github.com/pu9ak/latency-bound-inf/commit/2dd42fcc36fb860d882bba6d56e004db93219c17) of PR #21. The unit tests cover these changes.

**Run conditions:**

- Tenant: one measured tenant (Gemma 3 4B, llama-server in container `lbi-llama-server:v1`), timeslice sharing, T = 6 s, D = 6 s, time origin = the feeder clock start, 5 scheduled frames per cell.
- Power mode `120W` (`nvpmodel -q`). Clocks not pinned (no `jetson_clocks`). The GPU showed 12 SMs, not 20 (see the note below). These checks test the preflight logic, not latency, so the clock and SM state do not change the result.
- Load source: `nvidia-smi --query-gpu=utilization.gpu -lms=100`, total for the GPU.
- Load for the busy checks: a torch matmul loop (8192 × 8192) in the lerobot env.

**Limit calibration:** 60 s of samples on an idle GPU: 574 samples, peak 3 %, mean 0.09 %, 0 samples above 10 %. File: [`idle-gpu-util-60s.csv`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/idle-gpu-util-60s.csv).

**In-run check (extra, not an expected outcome):** `harness.compare`, column "GPU load", computed with the 1.0 s skip after each request. Data: [results folder](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks).

- Quiet cell `chk-alone-b`: 104 samples between requests, 0 above the limit, peak 2 %, verdict `clean`.
- Cell `chk-alone-a-20261130-202733`, with 1 s bursts started during the run: 101 samples, 19 above the limit, peak 87 %, verdict `contaminated`. `harness.compare` does not draw this cell.
- `s4-n1-10sm` (88 samples) and `s4-n1-6sm` (20 samples): `clean`. `s4-n1-4sm`: no samples between requests, because each frame took longer than T.
- After each of our requests, `nvidia-smi` showed our load for 0.10 to 0.49 s more (16 gaps). With a 0.2 s skip, `s4-n1-10sm` was `contaminated` from its own load. This is why the skip is now 1.0 s.

**Known problems:**

- With no `nvidia-smi`, the Thor run printed a Python traceback after the message. The controller now exits with only the message and status 1 (`test_no_nvidia_smi_with_a_real_engine_stops_the_whole_run_at_once` PASSED); not rerun on the Thor.
- `test_sleep_until_wakes_on_time_after_a_long_wait` fails on the Thor (Linux), not only on macOS. It also fails on the base branch. This is a feeder timing problem for #15.

**Reproduce:**

```bash
uv run pytest -v harness/tests/test_preflight.py
```

On the Thor, copy `check-configs/pr-checks-wait60.toml` from the results folder to `configs/`. Start the matmul loop, then:

```bash
uv run python -m harness.controller configs/pr-checks-wait60.toml --cells chk-alone-a chk-alone-b; echo "exit=$?"
```

```bash
uv run python -m harness.compare results/2026-11-30-preflight-and-partition-checks
```
