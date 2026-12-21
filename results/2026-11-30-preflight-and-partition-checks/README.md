# Thor checks for the GPU-load preflight (#11) and MPS partition sizes (#13), 2026-11-30

These are checks that the harness does what the two PRs say, not latency results. Every cell has
5 frames, the clocks were not pinned, and labmate jobs shared the GPU. Do not compare their
latencies with anything.

**Answer:**
- **#11:** the preflight passes a quiet GPU, and waits on a busy one (attempt `busy`, then `pass`).
  It skips a cell before its first frame when the GPU stays busy.
  It stops the run when `nvidia-smi` is missing.
- **#13:** MPS reported each requested partition size: 10, 6 and 4 SMs.

## Code and settings

- **Code:** [`5d0e127`](https://github.com/pu9ak/latency-bound-inf/commit/5d0e127) (branch `thor-checks-20261130`),
  a merge of PR #21 at `a7578a9` and PR #22 at `6d7987f`. The Thor cannot reach GitHub, so the
  code was copied there by rsync without `.git`. That is why `harness_commit` is empty in every
  manifest. The 6-SM capture ran with the capture fix of PR #22 (`61856e0`) copied in.
- **Configs:** `check-configs/`, copied from the Thor. They are copies of `configs/space_multitenancy.toml`
  with the `chk-alone-*` cells added and 5 frames per S4 cell. `pr-checks-wait30.toml` and
  `pr-checks-wait60.toml` differ only in `preflight_wait_s`.
- **Device:** power mode 120W (`nvpmodel -q` in each manifest), 12 SMs, not 20 (`gpu_sms` in the S4
  manifests). Tenant: Gemma 3 4B in container `lbi-llama-server:v1`, T = D = 6 s, with the feeder
  clock start as the time origin.
- **Raw cells:** `/data/projects/rohan/runs/pr-checks-20261130/` on the Thor (column `raw_dir` in `cells.csv`).

## Cells

| cell | what it checks | where to look |
|---|---|---|
| `chk-alone-b-20261130-202538` | busy (matmul load), then quiet: the cell runs | `manifests/` → `preflight.attempts` |
| `chk-alone-a-20261130-202448` | busy for the whole 60 s wait: the cell is skipped | `manifests/` → `skipped`, `preflight.stopped_waiting` |
| `chk-alone-a-20261130-202427` | no `nvidia-smi` on `PATH`, real engine: the run stops | `manifests/` → `aborted` |
| `chk-alone-a-20261130-202733` | 1 s bursts during the run: in-run check says `contaminated` | `gpu_util.csv`, `requests.csv` |
| `s4-n1-{10,6,4}sm-*` | partition size read back from MPS | `manifests/` → `tenancy.sms_verified`, `tenancy.lspart` |

The skipped cell has no row in `cells.csv`. Its manifest is kept as the record of why it did not run.

## Other files

- `idle-gpu-util-60s.csv`: 60 s of `nvidia-smi` load samples on a quiet GPU, to calibrate the 10 % limit.
- `profile-s4-n1-6sm/`: the visualizer capture of `s4-n1-6sm`. It has `meta.json` (`cuda_trace`,
  `tenancy`), `frames.jsonl` and `bundle.json` (`sms_assigned`). The nsys report and its SQLite
  export stay on the Thor in `/data/projects/rohan/profiles/20261130-214147-mps-sw-trace-check-p15/`.
  Labmate jobs held the GPU near 97 % during this capture, so its kernel times are not a result.
- `preflight.csv` is empty. These cells come from before the preflight samples moved to a CSV,
  so each cell's samples are in its manifest, under `preflight.attempts[].samples`.

## Caveats

- In these cells, `nvidia-smi` kept showing our own request's load for 0.10 to 0.49 s after its last
  token (16 gaps). With the old 0.2 s guard, `s4-n1-10sm` was wrongly flagged `contaminated`.
  The guard is now 1.0 s (`harness/report.py`, `GAP_GUARD_S`).
- `s4-n1-4sm` takes longer than T per frame, so it has no gaps between requests, and the in-run
  check is `n/a` for it.

## Rebuild

On the Thor, from a checkout of this commit:

```bash
uv run python -m harness.collect /data/projects/rohan/runs/pr-checks-20261130/*/ -o results/2026-11-30-preflight-and-partition-checks
```

```bash
uv run python -m harness.compare results/2026-11-30-preflight-and-partition-checks
```
