<!-- Draft results comment for issue #13. Not posted. Post it after PR #22 merges.
     The evidence links point at 2dd42fc, the squash merge of PR #21, which added the results folder. -->

**Decision:** Close the issue after PR #22 merges

The harness sets the size of an MPS partition and records the SM count that MPS reports. On the Thor, MPS reported each requested size. A capture of the 6-SM cell opens in the visualizer and shows "6 of 12 SMs (MPS partition, read back by lspart)".

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the partition size to 6 SMs. Make sure that MPS reports a partition with 6 SMs. | Thor, 2026-11-30. Cell `s4-n1-6sm`: `sms_requested` = [6], `sms_verified` = [6], `gpu_sms` = 12, `sms_per_chunk` = 2. The raw `lspart` text shows 3 chunks / 6 SMs used and 3 chunks / 6 SMs free. Cells `s4-n1-10sm` and `s4-n1-4sm` also reported their requested size ([10], [4]). Each cell sent 5 of 5 frames. | [`s4-n1-6sm-20261130-202106.json`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/manifests/s4-n1-6sm-20261130-202106.json) → `tenancy` | None |
| Open the saved capture in the visualizer. Make sure that it shows the verified 6-SM count. For the later per-SM view, check that the display shows the activity for the assigned SMs. If the view uses a model, make sure that it labels the activity as an estimate. | Thor, 2026-11-30, capture of `s4-n1-6sm`, 5 frames at a 15 s period. The viewer header and the "SMs assigned" tile show "6 of 12 SMs (MPS partition, read back by lspart)". The capture has 5 frames with 5,542 kernels each (the 2026-11-19 timeslice capture has 5,475). The waves column says "on the 6 assigned SMs: an estimate from an occupancy model, not a measurement". There is no per-SM view yet. | [`profile-s4-n1-6sm/`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/profile-s4-n1-6sm) (`bundle.json` → `sms_assigned`, `meta.json` → `cuda_trace`). The nsys report stays on the Thor: `/data/projects/rohan/profiles/20261130-214147-mps-sw-trace-check-p15`. | The per-SM view moves to #17. |

**Capture fix:** The first capture under MPS recorded no kernels (`/data/projects/rohan/profiles/20261130-202911-pr22-s4-6sm-check`). Cause: on the Thor (Blackwell), nsys uses the hardware CUDA trace by default. That trace does not support MPS clients. nsys falls back to the software trace only when the trace stops, and then records no CUDA events. A 20-iteration torch matmul under a private MPS daemon gave the same result: 21 kernels without MPS, no kernel table with MPS. With `--trace=cuda-sw` under MPS it gave 21 kernels. `visualizer/capture.py` now uses `--trace=cuda-sw` for cells with `sharing` = `mps` or `mps-partitioned` and records `cuda_trace` (`software` or `hardware`) in `meta.json`. The software trace costs more for each kernel, so compare kernel times only between captures with the same `cuda_trace`. Two more fixes: the "of N" total now comes from the `lspart` read-back (inside a partition, nsys reports only the partition's SMs), and a report without kernels now gives a clear error.

**Tested revision:** Outcome 1 ran at [5d0e127](https://github.com/pu9ak/latency-bound-inf/commit/5d0e127) (branch `thor-checks-20261130`). This commit merges PR #22 at `6d7987f` and PR #21 at `a7578a9`. Outcome 2 ran at the same commit, with the capture fix [61856e0](https://github.com/pu9ak/latency-bound-inf/commit/61856e05c4fffe3b5c88a23de1e3b3a3111f4bee) copied in. The Thor cannot reach GitHub, so rsync copied the code to `~/lbi-pr21-22`. The copy has no `.git`, so `harness_commit` is empty in each manifest. The check configs are in [`check-configs/`](https://github.com/pu9ak/latency-bound-inf/blob/2dd42fcc36fb860d882bba6d56e004db93219c17/results/2026-11-30-preflight-and-partition-checks/check-configs). They set 5 frames per S4 cell and add a 7-SM cell.

Changes after the test, not run on the Thor:

- `d374365`: each manifest records the GPU power-gating mask.
- `3d94aee`: `--cuda-trace` forces the software trace on a timeslice capture.
- `f8a2b91`: cell `s4-n1-12sm`.
- `--check` prints the partition sizes of each cell. The manifest records `sms_planned`, and `sms_requested` is empty for an equal split. The viewer shows "?" for the total SMs of an older partitioned capture.
- A cell with partitions that need more SMs than the GPU has is skipped, and the other cells run. The run then ends with exit status 3. A size that is not a whole number of chunks still stops the run before the first cell, with exit status 1. `--check` gives the same exit status as a run.
- A skipped cell that does not fit writes a manifest with `"skipped": "does_not_fit"` and the `lspart` text. Every partitioned cell in `configs/space_multitenancy.toml` now sets `sms_per_tenant` to the 20-SM equal split, so on a 12-SM boot these cells are skipped, not run on smaller partitions.
- The visualizer compares the MPS count (`sms_verified`, MPS's own accounting) with the SM count that nsys saw inside the partition, and warns if they differ. For the 2026-11-30 capture both are 6.
- Each manifest records the MPS processes that were running before the cell's daemon started (`tenancy.other_mps_at_start`). It is not known whether partitions of two MPS daemons can share SMs.

The unit tests cover these changes.

**Run conditions:**

- One tenant (the measured tenant, Gemma 3 4B in container `lbi-llama-server:v1`), `sharing = "mps-partitioned"`, private MPS daemon in `~/.lbi-mps`. T = 6 s, 5 scheduled frames per cell.
- Power mode `120W` (`nvpmodel -q`). Clocks not pinned. During the outcome 2 capture, labmate jobs kept the GPU load at about 97 %, so its kernel times are not a result.
- **The GPU showed 12 SMs, not 20.** MPS `lspart` and torch `multi_processor_count` both gave 12. The 2026-11-19 manifests show 20. 12 SMs agrees with the GPU power-gating mask of the 90W and 70W modes. A probable cause is a power-mode change that takes effect only after a reboot (the Thor rebooted on 2026-11-30 at 16:39). Because of this, cell `s4-n1-20sm` cannot run, and no timing from this run compares with 2026-11-19.
- Engine p50 (5 frames, clocks not pinned, not a result): 10 SMs 2.63 s, 6 SMs 4.28 s, 4 SMs 6.34 s. Time outside the engine: about 160 ms.

**Dry run (`--check`):** On the 12-SM GPU, the check refused `s4-n1-20sm` ("needs 20 SMs, 12 are free") and a 7-SM cell ("not a whole number of chunks"). It started no cell and exited with status 1. This ran before the change that skips a cell that is too big for the GPU. With the current code, the 7-SM cell alone gives exit status 1, and `s4-n1-20sm` alone gives exit status 3. The check reads the SM count from the device, so the same config gives a different answer on a 20-SM GPU.

**Reproduce:**

```bash
uv run pytest harness/tests/test_tenancy.py harness/tests/test_partition_check.py visualizer/tests/test_bundle.py
```

On the Thor:

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells s4-n1-20sm s4-n1-10sm s4-n1-6sm s4-n1-4sm --check; echo "exit=$?"
```

```bash
jq -c '.tenancy | {sms_requested, sms_verified, gpu_sms, sms_per_chunk}' results/2026-11-30-preflight-and-partition-checks/manifests/s4-n1-6sm-20261130-202106.json
```

```bash
uv run python -m visualizer.capture configs/space_multitenancy.toml --name s4-6sm --cell s4-n1-6sm --frames 5 --period 15
```
