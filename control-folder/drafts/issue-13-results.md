<!-- Draft results comment for issue #13. Not posted. Post it after PR #22 merges.
     The 2026-11-30 evidence links point at 2dd42fc, the squash merge of PR #21, which added that results folder.
     The 2026-12-02 links point at ae86c1b on the PR #22 branch. If PR #22 is squash-merged, change them to the merge commit. -->

**Decision:** Close the issue after PR #22 merges

The harness sets the size of an MPS partition and records the SM count that MPS reports. On the Thor, MPS reported each requested size. Inside the 6-SM partition, nsys also reported 6 SMs. That check does not use the MPS count. A capture of the 6-SM cell opens in the visualizer and shows "6 of 12 SMs (MPS partition, read back by lspart)".

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the partition size to 6 SMs. Make sure that MPS reports a partition with 6 SMs. | Thor, 2026-11-30. Cell `s4-n1-6sm`: `sms_requested` = [6], `sms_verified` = [6], `gpu_sms` = 12, `sms_per_chunk` = 2. The raw `lspart` text shows 3 chunks / 6 SMs used and 3 chunks / 6 SMs free. Cells `s4-n1-10sm` and `s4-n1-4sm` also reported their requested size ([10], [4]). Each cell sent 5 of 5 frames. Independent check: in the capture of `s4-n1-6sm`, nsys inside the partition reported 6 SMs (`gpu.sms` = 6). Thor, 2026-12-02, PR head `8ac211e`: a new 6-SM partition gave `sms_verified` = [6], `gpu_sms` = 12. | [`s4-n1-6sm-20261130-202106.json`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/manifests/s4-n1-6sm-20261130-202106.json) → `tenancy`; [`profile-s4-n1-6sm/bundle.json`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/profile-s4-n1-6sm/bundle.json) → `gpu.sms`; [`partition-6sm.txt`](https://github.com/pu9ak/latency-bound-inf/blob/ae86c1b43cfe7f9e3cfe1543e421236b46d1a3f1/results/2026-12-02-pr22-partition-checks/check-output/partition-6sm.txt) | None |
| Open the saved capture in the visualizer. Make sure that it shows the verified 6-SM count. For the later per-SM view, check that the display shows the activity for the assigned SMs. If the view uses a model, make sure that it labels the activity as an estimate. | Thor, 2026-11-30, capture of `s4-n1-6sm`, 5 frames at a 15 s period. The viewer header and the "SMs assigned" tile show "6 of 12 SMs (MPS partition, read back by lspart)". The capture has 5 frames with 5,542 kernels each (the 2026-11-19 timeslice capture has 5,475). The waves column says "on the 6 assigned SMs: an estimate from an occupancy model, not a measurement". There is no per-SM view yet. | [`profile-s4-n1-6sm/`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/profile-s4-n1-6sm) (`bundle.json` → `sms_assigned`, `meta.json` → `cuda_trace`). The nsys report stays on the Thor: `/data/projects/rohan/profiles/20261130-214147-mps-sw-trace-check-p15`. | The per-SM view moves to #17. |

**Capture fix:** The first capture under MPS recorded no kernels (`/data/projects/rohan/profiles/20261130-202911-pr22-s4-6sm-check`). Cause: on the Thor (Blackwell), nsys uses the hardware CUDA trace by default. That trace does not support MPS clients. nsys falls back to the software trace only when the trace stops, and then records no CUDA events. A 20-iteration torch matmul under a private MPS daemon gave the same result: 21 kernels without MPS, no kernel table with MPS. With `--trace=cuda-sw` under MPS it gave 21 kernels. `visualizer/capture.py` now uses `--trace=cuda-sw` for cells with `sharing` = `mps` or `mps-partitioned` and records `cuda_trace` (`software` or `hardware`) in `meta.json`. The software trace costs more for each kernel, so compare kernel times only between captures with the same `cuda_trace`. Two more fixes: the "of N" total now comes from the `lspart` read-back (inside a partition, nsys reports only the partition's SMs), and a report without kernels now gives a clear error.

**Tested revision:** Outcome 1 ran at [5d0e127](https://github.com/pu9ak/latency-bound-inf/commit/5d0e127) (branch `thor-checks-20261130`). This commit merges PR #22 at `6d7987f` and PR #21 at `a7578a9`. Outcome 2 ran at the same commit, with the capture fix [61856e0](https://github.com/pu9ak/latency-bound-inf/commit/61856e05c4fffe3b5c88a23de1e3b3a3111f4bee) copied in. The Thor cannot reach GitHub, so rsync copied the code to `~/lbi-pr21-22`. The copy has no `.git`, so `harness_commit` is empty in each manifest. The check configs are in [`check-configs/`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/check-configs). They set 5 frames per S4 cell and add a 7-SM cell.

**Rerun at the PR head:** Thor, 2026-12-02, commit [8ac211e](https://github.com/pu9ak/latency-bound-inf/commit/8ac211e), copied with `git archive` to `~/lbi-pr22-8ac211e`. Same boot as 2026-11-30: power-gating mask 17353, 12 SMs. No frames were sent. All output is in [`2026-12-02-pr22-partition-checks/`](https://github.com/pu9ak/latency-bound-inf/blob/ae86c1b43cfe7f9e3cfe1543e421236b46d1a3f1/results/2026-12-02-pr22-partition-checks).

- The four `--check` cases gave exit status 3, 1, 3 and 0 (table in the folder README).
- A new 6-SM partition gave `sms_verified` = [6]. No other MPS process ran before or after.
- A real run of `s4-n1-20sm` skipped the cell and exited with status 3. The cell directory has a manifest with `"skipped": "does_not_fit"`, 0 frames, the `lspart` text and `device.gpu_pg_mask` = 17353.
- Every partitioned cell in `configs/space_multitenancy.toml` now sets `sms_per_tenant` to the 20-SM equal split. On this boot the 15 cells with 2, 3 or 5 tenants do not fit, so a run skips them. They do not run on smaller partitions.

Not run on the Thor; the unit tests cover these changes:

- `3d94aee`: `--cuda-trace` forces the software trace on a timeslice capture.
- The visualizer compares the MPS count with the SM count that nsys reported inside the partition. A difference gives a warning. A test checks the saved 2026-11-30 capture: both counts are 6.
- `s4-n1-12sm` was checked with `--check` (a [12] partition), but not run.

**Run conditions:**

- One tenant (the measured tenant, Gemma 3 4B in container `lbi-llama-server:v1`), `sharing = "mps-partitioned"`, private MPS daemon in `~/.lbi-mps`. T = 6 s, 5 scheduled frames per cell.
- Power mode `120W` (`nvpmodel -q`). Clocks not pinned. During the outcome 2 capture, labmate jobs kept the GPU load at about 97 %, so its kernel times are not a result.
- **The GPU showed 12 SMs, not 20.** MPS `lspart` and torch `multi_processor_count` both gave 12. The 2026-11-19 manifests show 20. 12 SMs agrees with the GPU power-gating mask of the 90W and 70W modes. A probable cause is a power-mode change that takes effect only after a reboot (the Thor rebooted on 2026-11-30 at 16:39). Because of this, cell `s4-n1-20sm` cannot run, and no timing from this run compares with 2026-11-19.
- Engine p50 (5 frames, clocks not pinned, not a result): 10 SMs 2.63 s, 6 SMs 4.28 s, 4 SMs 6.34 s. Time outside the engine: about 160 ms.

**Dry run (`--check`):** On 2026-11-30, on the 12-SM GPU, the check refused `s4-n1-20sm` ("needs 20 SMs, 12 are free") and a 7-SM cell ("not a whole number of chunks"). It started no cell and exited with status 1. That code stopped the run for both problems. On 2026-12-02 at `8ac211e`, the 7-SM cell gave exit status 1 ([output](https://github.com/pu9ak/latency-bound-inf/blob/ae86c1b43cfe7f9e3cfe1543e421236b46d1a3f1/results/2026-12-02-pr22-partition-checks/check-output/check-7sm-config-error.txt)). `s4-n1-20sm` alone gave exit status 3 ([output](https://github.com/pu9ak/latency-bound-inf/blob/ae86c1b43cfe7f9e3cfe1543e421236b46d1a3f1/results/2026-12-02-pr22-partition-checks/check-output/check-20sm-too-big.txt)). The check reads the SM count from the device, so the same config gives a different answer on a 20-SM GPU.

**Reproduce:**

```bash
uv run pytest harness/tests/test_tenancy.py harness/tests/test_partition_check.py visualizer/tests/test_bundle.py
```

On the Thor, in a copy of the code at the repository root, with the commit in `COMMIT`. The script writes to `/data/projects/rohan/runs/pr22-checks-<commit>/`:

```bash
cp results/2026-12-02-pr22-partition-checks/check-output/thor_check.sh . && bash thor_check.sh
```

```bash
jq -c '.tenancy | {sms_requested, sms_verified, gpu_sms, sms_per_chunk}' results/2026-11-30-preflight-and-partition-checks/manifests/s4-n1-6sm-20261130-202106.json
```

```bash
uv run python -m visualizer.capture configs/space_multitenancy.toml --name s4-6sm --cell s4-n1-6sm --frames 5 --period 15
```
