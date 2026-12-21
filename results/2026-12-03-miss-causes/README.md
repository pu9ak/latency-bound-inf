# Why each missed frame missed: three saved cells (#5, 2026-12-03)

**Question:** For each missed frame in a saved cell, does the miss-cause rule from #5
(`overwritten`, `queued`, `slow_service`, `unknown`) agree with the cell's timeline?
In a cell with busy neighbours, do slow frames line up with GPU load spikes?

**Answer:** The causes agree with the timelines. In both the partitioned cells, every
served miss is `slow_service`: the median service time is already above the deadline
(D = T), so the deadline cannot be met at that partition size. Neighbour bursts are not
the cause: in the co-tenant cell, the frame that overlapped both neighbours was only
about 1.5% slower than the median. GPU load cannot show this, because nvidia-smi reports
total load, and our own frame keeps it at about 98%. The neighbours' request logs can
(`neighbour_overlap_s`). This is a first look at small cells (5 to 27 frames), not a
measurement.

These are saved cells. No new frame was sent for this folder.

| Cell | Setting | Frames scheduled | Missed | Causes (overwritten / queued / slow_service / unknown) | Median service vs. D = T |
|---|---|---|---|---|---|
| `q-n1-alone-20261119-151449` | alone, container, whole GPU (time-sliced), T = 6 s | 27 (60 requested; stopped by Ctrl-C) | 1 | 0 / 0 / 0 / 1 | 1554 ms < 6000 ms |
| `s4-n1-4sm-20261130-202225` | alone, container, 4-SM MPS partition, T = 6 s | 5 | 5 | 0 / 0 / 5 / 0 | 6496 ms > 6000 ms |
| `smoke-3-partitioned-bursty-20261119-150538` | 3 tenants, container, 6-SM MPS partitions, bursty neighbours, T = 3 s | 8 | 8 | 2 / 0 / 6 / 0 | 4425 ms > 3000 ms |

The numbers in this table are copied from `command-output/`, which the commands below print.

- **`q-n1-alone`:** the only miss is frame 26, an error (`ConnectError`). The manifest says
  `"aborted": "KeyboardInterrupt()"`: the interrupt stopped llama-server, and the frame that
  was being sent failed. This is not a deadline miss of a normal run (#27). The other 26
  frames answered in about 1.55 s against a 6 s deadline. Their GPU clock at send had a median of
  315 MHz (the governor floor), and they ran at 1386 MHz.
- **`s4-n1-4sm`:** each frame takes about 6.5 s of service against a 6 s period. The wait
  grows by about 0.5 s per frame (0.1, 516, 1018, 1515, 2004 ms), and `in_service_req_id`
  chains each frame to the one before it. The timeline shows the same: latency climbs in a
  straight line (6.5 to 8.5 s), the clock is at 1386 MHz apart from a dip to about 1000 MHz
  at frame 0's send, and load is at 98% during each frame.
- **`smoke-3-partitioned-bursty`:** frames 3 and 6 were overwritten, blocked by frames 2 and
  5. Service per served frame against neighbour overlap (send to answer):

  | Frame | Service, ms | Neighbour 1 overlap, s | Neighbour 2 overlap, s |
  |---|---|---|---|
  | 0 | 4408.7 | 0 | 0 |
  | 1 | 4447.6 | 4.16 | 0 |
  | 2 | 4421.4 | 4.42 | 0 |
  | 4 | 4403.4 | 4.40 | 0 |
  | 5 | 4428.4 | 4.43 | 0.93 |
  | 7 | 4492.4 | 4.49 | 4.49 |

  Frame 0 had no neighbour active and took 4408.7 ms. The 6-SM partition makes a frame about
  2.8x slower than the alone cell's 1554 ms. Neighbour overlap adds at most 67 ms.

## Caveats

- No saved cell has a `queued` miss. That needs a median service below T and an occasional
  long frame. The unit tests in `harness/tests/test_misses.py` cover it.
- All three cells ran llama-server in a container. Their `co_tenants` lists include our own
  server (#26), so `n_co_tenants` counts our own server. The lists also include the MPS
  server in the partitioned cells.
- The cells come from the 2026-11-19 and 2026-11-30 boots. The clock was not pinned in either.

## Files

- `raw/<cell>/`: `manifest.json`, `records.jsonl`, `gpu_util.csv` and the neighbours'
  `background-*.jsonl`, verbatim, for `q-n1-alone` and `smoke-3-partitioned-bursty`.
  The raw records of `s4-n1-4sm` are already in
  [`../2026-11-30-preflight-and-partition-checks/`](../2026-11-30-preflight-and-partition-checks/).
- `raw.sha256`: checksums of every raw file used, including each cell's `power.csv`
  (216 KB to 536 KB, 10 ms samples), which stays on the Thor under
  `/data/projects/rohan/runs/` and is not copied here.
- `command-output/<cell>.txt`: the report summary that each command printed.
  `command-output/<cell>-misses.csv`: the per-miss table it wrote. Both are command output,
  regenerable from the raw files, kept as the evidence for #5.
- `figures/timeline-<cell>.png`: the timelines the misses were checked against.
- `thor_report.sh`: the script that made all of the above. On the Thor it writes them under
  `/data/projects/rohan/runs/miss-causes-<commit>/` (`report-output/` there is `command-output/` here).

## Reproduce

On the Thor, in a copy of the code at commit `9675270` (repository root), write the commit
to `COMMIT`, then:

```bash
cp results/2026-12-03-miss-causes/thor_report.sh . && bash thor_report.sh
```

For one cell:

```bash
uv run python -m harness.report /data/projects/rohan/runs/pr-checks-20261130/s4-n1-4sm-20261130-202225 --figures <dir> --misses <dir>/misses.csv
```
