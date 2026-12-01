<!-- Draft results comment for pulak999/latency-bound-inf#13. Not posted.
     Do the "Thor checks still needed" below, fill in the TODO cells, then post
     before anyone closes the issue. Delete this comment and the Thor section before posting. -->

**Decision:** Keep the issue open

The harness can now set the size of an MPS partition and records the SM count that MPS reports. The 6-SM run on the Thor and the visualizer check of its capture are still to do.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the partition size to 6 SMs. Make sure that MPS reports a partition with 6 SMs. | Code and unit tests only. Cell `s4-n1-6sm` sets `sms_per_tenant = 6`. The harness reads the GPU SM count and chunk size from MPS `lspart`. It requests 6 / chunk = 3 chunks with `sm_partition add`. It reads `lspart` again and records the decrease in free SMs as `tenancy.sms_verified` in `manifest.json`. The cell stops if MPS reports another size. Against a fake MPS control: 3 chunks requested, `sms_verified = [6]`, `gpu_sms = 20`, `sms_per_chunk = 2`. `uv run pytest`: 85 passed, 1 failed (`test_sleep_until_wakes_on_time_after_a_long_wait`, macOS timer jitter; it also fails on the base branch). No Thor run: `ssh jetson-thor` timed out on 2026-11-30. | [1550eab](https://github.com/pulak999/latency-bound-inf/commit/1550eab) (push the branch first), `harness/tests/test_tenancy.py`, `harness/tests/test_partition_check.py` | Run `s4-n1-6sm` on the Thor. Link its `manifest.json` with `tenancy.sms_verified = [6]` and the raw `tenancy.lspart` text (14 free SMs, 6 used). |
| Open the saved capture in the visualizer. Make sure that it shows the verified 6-SM count. For the later per-SM view, check that the display shows the activity for the assigned SMs. If the view uses a model, make sure that it labels the activity as an estimate. | The bundle has `sms_assigned` from `meta.json` → `tenancy.sms_verified`, not from the config. For older captures without it, the bundle uses `tenancy.sms_per_tenant`, labelled "from config (not read back)". The "of N" total is `gpu.sms` from the nsys capture. The viewer shows "6 of 20 SMs (MPS partition, read back by lspart)" in the header, an "SMs assigned" tile and the library list. Checked with a hand-made bundle on a Mac, not with a capture. The waves column uses the assigned SMs and is labelled "estimate from an occupancy model, not a measurement". There is no per-SM view yet. | [1550eab](https://github.com/pulak999/latency-bound-inf/commit/1550eab), `visualizer/tests/test_bundle.py` | Capture `s4-n1-6sm` on the Thor and open it in the viewer. Save the link. The per-SM view moves to #17 after Milestone 4. |

**Tested revision:** [1550eab](https://github.com/pulak999/latency-bound-inf/commit/1550eab) on branch `claude/mps-partition-size-d316a9`. No local changes. Not pushed yet.

**Run conditions:** One tenant (the measured tenant), `sharing = "mps-partitioned"`, `sms_per_tenant` = 20, 10, 6 or 4 (cells `s4-n1-20sm`, `s4-n1-10sm`, `s4-n1-6sm`, `s4-n1-4sm`). T = 6 s, 60 frames, container placement. The 20-SM baseline is also an MPS partition, so the sweep differs only in SM count. Private MPS daemon in `~/.lbi-mps`. Record the co-tenant GPU processes from `nvidia-smi` and the `nvpmodel -q` mode with the run.

**Note:** The harness does not hard-code the Thor's SM count and chunk size. It reads them from MPS `lspart`. Config load checks only device-independent rules. Before the first cell starts, the controller starts a short private MPS daemon. It reads `lspart` once and checks the partition sizes of every selected cell. If a size does not fit, the controller names each bad cell and runs no cell. `--check` runs only this check. Use `--check` on the Thor before you leave an overnight run.

**Reproduce:**

```bash
uv run pytest harness/tests/test_tenancy.py harness/tests/test_partition_check.py visualizer/tests/test_bundle.py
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

2. Do the dry run first. It must print `check: 4 cell(s) OK` with no "skipped" line, and exit 0. It starts a short private MPS daemon and creates no partition.

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells s4-n1-20sm s4-n1-10sm s4-n1-6sm s4-n1-4sm --check; echo "exit=$?"
```

3. Make sure that the dry run refuses a bad size before any cell starts. Copy the config, set the 6-SM cell to 7 SMs, and check it. Expect `check: cell s4-n1-6sm: sms_per_tenant [7] is not a whole number of chunks: this GPU has 20 SMs in chunks of 2` and exit 1.

```bash
sed '/id = "s4-n1-6sm"/,/^placement/ s/sms_per_tenant = 6/sms_per_tenant = 7/' configs/space_multitenancy.toml > /tmp/s4-bad.toml
```

```bash
uv run python -m harness.controller /tmp/s4-bad.toml --cells s4-n1-20sm s4-n1-6sm --check; echo "exit=$?"
```

4. Record the GPU state.

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv && nvpmodel -q
```

5. Run each S4 cell for a few frames. `--max-minutes` is one budget for every cell in a call, so run the cells one at a time. Three minutes covers model load, 5 warm-up frames and about 15 measured frames at T = 6 s.

```bash
for sms in 20 10 6 4; do uv run python -m harness.controller configs/space_multitenancy.toml --cells s4-n1-${sms}sm --max-minutes 3; done
```

6. Read the SM counts that MPS reports from each manifest. Expect `sms_verified` = [20], [10], [6] and [4], `gpu_sms` = 20 and `sms_per_chunk` = 2.

```bash
for m in /data/projects/rohan/runs/space-multitenancy-v1/s4-n1-*sm-*/manifest.json; do echo "$m"; jq -c '{cell: .cell_id, aborted, tenancy: (.tenancy | {sms_requested, sms_verified, gpu_sms, sms_per_chunk, partitions})}' "$m"; done
```

```bash
jq -r '.tenancy.lspart' /data/projects/rohan/runs/space-multitenancy-v1/s4-n1-6sm-*/manifest.json
```

7. If the dry run or a cell stops with "could not read lspart" or "lspart reports ...", MPS printed `lspart` in a format the parser does not expect. Copy the error text and the MPS log (`~/.lbi-mps/log/control.log`) to the issue.

8. Capture the 6-SM cell and open it in the viewer (outcome 2).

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
