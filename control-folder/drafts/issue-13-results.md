<!-- Draft results comment for pulak999/latency-bound-inf#13. Not posted.
     Fill the TODO cells after the Thor run, then post before anyone closes the issue. -->

**Decision:** Keep the issue open

The harness can now set the size of an MPS partition and records the SM count that MPS reports. The 6-SM run on the Thor and the visualizer check of its capture are still to do.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the partition size to 6 SMs. Make sure that MPS reports a partition with 6 SMs. | Code and unit tests only. Cell `s4-n1-6sm` sets `sms_per_tenant = 6`. The harness requests 3 chunks with `sm_partition add`. It reads `lspart` again and records the decrease in free SMs as `tenancy.sms_verified` in `manifest.json`. The cell stops if MPS reports another size. Against a fake MPS control: 3 chunks requested, `sms_verified = [6]`. `uv run pytest`: 75 passed. No Thor run: `ssh jetson-thor` timed out on 2026-11-30. | [9419c17](https://github.com/pulak999/latency-bound-inf/commit/9419c17) (push the branch first), `harness/tests/test_tenancy.py` | Run `s4-n1-6sm` on the Thor. Link its `manifest.json` with `tenancy.sms_verified = [6]` and the raw `tenancy.lspart` text (14 free SMs, 6 used). |
| Open the saved capture in the visualizer. Make sure that it shows the verified 6-SM count. For the later per-SM view, check that the display shows the activity for the assigned SMs. If the view uses a model, make sure that it labels the activity as an estimate. | The bundle has `sms_assigned` from `meta.json` → `tenancy.sms_verified`, not from the config. The viewer shows "6 of 20 SMs (MPS partition, read back by lspart)" in the header, an "SMs assigned" tile and the library list. Checked with a hand-made bundle on a Mac, not with a capture. The waves column uses the assigned SMs and is labelled "estimate from an occupancy model, not a measurement". There is no per-SM view yet. | [9419c17](https://github.com/pulak999/latency-bound-inf/commit/9419c17), `visualizer/tests/test_bundle.py` | Capture `s4-n1-6sm` on the Thor and open it in the viewer. Save the link. The per-SM view moves to #17 after Milestone 4. |

**Tested revision:** [9419c17](https://github.com/pulak999/latency-bound-inf/commit/9419c17) on branch `claude/mps-partition-size-d316a9`. No local changes. Not pushed yet.

**Run conditions:** One tenant (the measured tenant), `sharing = "mps-partitioned"`, `sms_per_tenant = 6`, T = 6 s, 60 frames, container placement. Private MPS daemon in `~/.lbi-mps`. Record the co-tenant GPU processes from `nvidia-smi` and the `nvpmodel -q` mode with the run.

**Reproduce:**

```bash
uv run pytest harness/tests/test_tenancy.py visualizer/tests/test_bundle.py
```

On the Thor (TODO: run these, then fill in the links above):

```bash
cd ~/latency-bound-inf && git fetch origin && git checkout claude/mps-partition-size-d316a9
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv && nvpmodel -q
uv run python -m harness.controller configs/space_multitenancy.toml --cells s4-n1-6sm --max-minutes 10
jq '.tenancy | {sms_requested, sms_verified, partitions}, .tenancy.lspart' /data/projects/rohan/runs/space-multitenancy-v1/s4-n1-6sm-*/manifest.json
uv run python -m visualizer.capture configs/space_multitenancy.toml --name s4-6sm --cell s4-n1-6sm --frames 5
uv run python -m visualizer.serve   # on the Mac: ssh -L 8765:127.0.0.1:8765 jetson-thor, open http://127.0.0.1:8765
```
