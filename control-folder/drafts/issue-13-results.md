<!-- Draft results comment for issue #13. Not posted.
     Outcome 1 has Thor evidence. Outcome 2 is blocked: nsys records no kernels under MPS.
     Change the commit links to the merged commit before posting. -->

**Decision:** Keep the issue open

The harness sets the size of an MPS partition and records the SM count that MPS reports. On the Thor, MPS reported each requested size. The visualizer check failed: a capture under MPS has no kernel records.

| Required outcome | Observed result | Verify here | Remaining work |
|---|---|---|---|
| Set the partition size to 6 SMs. Make sure that MPS reports a partition with 6 SMs. | Thor, 2026-11-30. Cell `s4-n1-6sm`: `sms_requested` = [6], `sms_verified` = [6], `gpu_sms` = 12, `sms_per_chunk` = 2. The raw `lspart` text shows 3 chunks / 6 SMs used and 3 chunks / 6 SMs free. Cells `s4-n1-10sm` and `s4-n1-4sm` also reported their requested size ([10], [4]). Each cell sent 5 of 5 frames. | `/data/projects/rohan/runs/pr-checks-20261130/s4-n1-6sm-20261130-202106/manifest.json` → `tenancy` | None |
| Open the saved capture in the visualizer. Make sure that it shows the verified 6-SM count. For the later per-SM view, check that the display shows the activity for the assigned SMs. If the view uses a model, make sure that it labels the activity as an estimate. | The capture of `s4-n1-6sm` ran, but the nsys trace has no kernel table. The bundle build stopped with `sqlite3.OperationalError: no such table: CUPTI_ACTIVITY_KIND_KERNEL`. `sms_assigned` from the capture's `meta.json` gives `{sms: 6, of: 12, source: "MPS partition, read back by lspart"}`. All earlier captures (2026-11-19) used timeslice sharing; no MPS capture has worked. Possible cause, not checked: the kernels run in the MPS server process, which nsys does not trace. The viewer code was checked only with a hand-made bundle on a Mac. | `/data/projects/rohan/profiles/20261130-202911-pr22-s4-6sm-check`; [6d7987f](https://github.com/pu9ak/latency-bound-inf/commit/6d7987f1cd385b4c78e749aca865a167b587bc43) `visualizer/tests/test_bundle.py` | Find a way to record kernels under MPS (for example, run the MPS server under nsys). Then capture `s4-n1-6sm` and open it in the viewer. The per-SM view moves to #17. |

**Tested revision:** PR head [6d7987f](https://github.com/pu9ak/latency-bound-inf/commit/6d7987f1cd385b4c78e749aca865a167b587bc43). The Thor ran a local merge of PR #21 and PR #22 (5d0e127, not pushed), copied by rsync to `~/lbi-pr21-22`, because the Thor cannot reach GitHub. The check configs `configs/pr-checks*.toml` exist only on the Thor. They set 5 frames per S4 cell and add a 7-SM cell.

**Run conditions:**

- One tenant (the measured tenant, Gemma 3 4B in container `lbi-llama-server:v1`), `sharing = "mps-partitioned"`, private MPS daemon in `~/.lbi-mps`. T = 6 s, 5 scheduled frames per cell.
- Power mode `120W` (`nvpmodel -q`). Clocks not pinned.
- **The GPU showed 12 SMs, not 20.** MPS `lspart` and torch `multi_processor_count` both gave 12. The 2026-11-19 manifests show 20. 12 SMs agrees with the GPU power-gating mask of the 90W and 70W modes. A probable cause is a power-mode change that takes effect only after a reboot (the Thor rebooted on 2026-11-30 at 16:39). Because of this, cell `s4-n1-20sm` cannot run, and no timing from this run compares with 2026-11-19.
- Engine p50 (5 frames, clocks not pinned, not a result): 10 SMs 2.63 s, 6 SMs 4.28 s, 4 SMs 6.34 s. Time outside the engine: about 160 ms.

**Dry run (`--check`):** On the 12-SM GPU, the check refused `s4-n1-20sm` ("needs 20 SMs, 12 are free") and a 7-SM cell ("not a whole number of chunks"). It started no cell and exited with status 1. The check reads the SM count from the device, so the same config gives a different answer on a 20-SM GPU.

**Reproduce:**

```bash
uv run pytest harness/tests/test_tenancy.py harness/tests/test_partition_check.py visualizer/tests/test_bundle.py
```

On the Thor:

```bash
uv run python -m harness.controller configs/space_multitenancy.toml --cells s4-n1-20sm s4-n1-10sm s4-n1-6sm s4-n1-4sm --check; echo "exit=$?"
```

```bash
jq -c '.tenancy | {sms_requested, sms_verified, gpu_sms, sms_per_chunk}' /data/projects/rohan/runs/pr-checks-20261130/s4-n1-6sm-20261130-202106/manifest.json
```

```bash
uv run python -m visualizer.capture configs/space_multitenancy.toml --name s4-6sm --cell s4-n1-6sm --frames 5
```
