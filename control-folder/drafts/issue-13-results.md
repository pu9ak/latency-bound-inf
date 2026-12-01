<!-- Draft results comment for pulak999/latency-bound-inf#13. Not posted.
     Do the "Thor checks still needed" below, fill in the TODO cells, then post
     before anyone closes the issue. Delete this comment and the Thor section before posting. -->

**Decision:** Keep the issue open

The harness can now set the size of an MPS partition and records the SM count that MPS reports. The 6-SM run on the Thor and the visualizer check of its capture are still to do.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the partition size to 6 SMs. Make sure that MPS reports a partition with 6 SMs. | Code and unit tests only. Cell `s4-n1-6sm` sets `sms_per_tenant = 6`. The harness reads the GPU SM count and chunk size from MPS `lspart`. It requests 6 / chunk = 3 chunks with `sm_partition add`. It reads `lspart` again and records the decrease in free SMs as `tenancy.sms_verified` in `manifest.json`. The cell stops if MPS reports another size. Against a fake MPS control: 3 chunks requested, `sms_verified = [6]`, `gpu_sms = 20`, `sms_per_chunk = 2`. `uv run pytest`: 79 passed, 1 failed (`test_sleep_until_wakes_on_time_after_a_long_wait`, macOS timer jitter; it also fails on the base branch). No Thor run: `ssh jetson-thor` timed out on 2026-11-30. | [6bdd9b5](https://github.com/pulak999/latency-bound-inf/commit/6bdd9b5) (push the branch first), `harness/tests/test_tenancy.py` | Run `s4-n1-6sm` on the Thor. Link its `manifest.json` with `tenancy.sms_verified = [6]` and the raw `tenancy.lspart` text (14 free SMs, 6 used). |
| Open the saved capture in the visualizer. Make sure that it shows the verified 6-SM count. For the later per-SM view, check that the display shows the activity for the assigned SMs. If the view uses a model, make sure that it labels the activity as an estimate. | The bundle has `sms_assigned` from `meta.json` → `tenancy.sms_verified`, not from the config. For older captures without it, the bundle uses `tenancy.sms_per_tenant`, labelled "from config (not read back)". The "of N" total is `gpu.sms` from the nsys capture. The viewer shows "6 of 20 SMs (MPS partition, read back by lspart)" in the header, an "SMs assigned" tile and the library list. Checked with a hand-made bundle on a Mac, not with a capture. The waves column uses the assigned SMs and is labelled "estimate from an occupancy model, not a measurement". There is no per-SM view yet. | [6bdd9b5](https://github.com/pulak999/latency-bound-inf/commit/6bdd9b5), `visualizer/tests/test_bundle.py` | Capture `s4-n1-6sm` on the Thor and open it in the viewer. Save the link. The per-SM view moves to #17 after Milestone 4. |

**Tested revision:** [6bdd9b5](https://github.com/pulak999/latency-bound-inf/commit/6bdd9b5) on branch `claude/mps-partition-size-d316a9`. No local changes. Not pushed yet.

**Run conditions:** One tenant (the measured tenant), `sharing = "mps-partitioned"`, `sms_per_tenant` = 20, 10, 6 or 4 (cells `s4-n1-20sm`, `s4-n1-10sm`, `s4-n1-6sm`, `s4-n1-4sm`). T = 6 s, 60 frames, container placement. The 20-SM baseline is also an MPS partition, so the sweep differs only in SM count. Private MPS daemon in `~/.lbi-mps`. Record the co-tenant GPU processes from `nvidia-smi` and the `nvpmodel -q` mode with the run.

**Note:** The harness does not hard-code the Thor's SM count and chunk size. It reads them from `lspart` when a cell starts. Config load checks only device-independent rules. A bad size therefore fails when its own cell starts, not at config load. In an overnight matrix, the earlier cells still run. The error gives the GPU SM count and the chunk size. The harness stops the MPS daemon before any tenant starts.

**Reproduce:**

```bash
uv run pytest harness/tests/test_tenancy.py visualizer/tests/test_bundle.py
```

## Thor checks still needed

Not part of the posted comment. Run these on the Thor, then fill in the TODO links above.

1. Get the branch. On the Mac, push it first: `git push -u origin claude/mps-partition-size-d316a9`.

```bash
ssh jetson-thor
```

```bash
cd ~/latency-bound-inf && git fetch origin && git checkout claude/mps-partition-size-d316a9
```

2. Record the GPU state.

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv && nvpmodel -q
```

3. Run each S4 cell for a few frames. `--max-minutes` is one budget for every cell in a call, so run the cells one at a time. Three minutes covers model load, 5 warm-up frames and about 15 measured frames at T = 6 s.

```bash
for sms in 20 10 6 4; do uv run python -m harness.controller configs/space_multitenancy.toml --cells s4-n1-${sms}sm --max-minutes 3; done
```

4. Read the SM counts that MPS reports from each manifest. Expect `sms_verified` = [20], [10], [6] and [4], `gpu_sms` = 20 and `sms_per_chunk` = 2.

```bash
for m in /data/projects/rohan/runs/space-multitenancy-v1/s4-n1-*sm-*/manifest.json; do echo "$m"; jq -c '{cell: .cell_id, aborted, tenancy: (.tenancy | {sms_requested, sms_verified, gpu_sms, sms_per_chunk, partitions})}' "$m"; done
```

```bash
jq -r '.tenancy.lspart' /data/projects/rohan/runs/space-multitenancy-v1/s4-n1-6sm-*/manifest.json
```

5. If a cell stops with "lspart reports ...", MPS printed `lspart` in a format the parser does not expect. Copy the error text and the MPS log (`~/.lbi-mps/log/control.log`) to the issue.

6. Capture the 6-SM cell and open it in the viewer (outcome 2).

```bash
uv run python -m visualizer.capture configs/space_multitenancy.toml --name s4-6sm --cell s4-n1-6sm --frames 5
```

```bash
uv run python -m visualizer.serve
```

On the Mac, open a tunnel, then open http://127.0.0.1:8765 and select `s4-6sm`. Expect the header to show "6 of 20 SMs (MPS partition, read back by lspart)".

```bash
ssh -L 8765:127.0.0.1:8765 jetson-thor
```
