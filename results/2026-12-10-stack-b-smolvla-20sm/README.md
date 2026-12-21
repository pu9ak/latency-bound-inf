# Stack B through the controller: SmolVLA repeat of the old run_b1 cell (#6, 2026-12-10)

**Question (#6):** Does a Stack B policy run through the shared controller from `configs/stack_b.toml`, with the same
timing and power records as Stack A, and does it repeat the old `run_b1.py` SmolVLA latency within 5%?

**Answer:** yes. From [`command-output/compare.txt`](command-output/compare.txt):

| run | runner | frames ok | latency p50 (ms) | p99 (ms) |
|---|---|---|---|---|
| `b1-smolvla-latency-20261012-203731` (Pulak, 2026-10-12) | `run_b1.py` | 20 / 20 | 289.2 | 305.6 |
| smolvla-T1-repeat (2026-12-10) | controller, `configs/stack_b.toml` | 20 / 20 | 284.9 | 319.3 |

- The new median is 1.5% below the old one (within the 5% bar). Neither run missed D = T = 1 s.
- The cell wrote `power.csv` (8,689 lines), `gpu_util.csv`, `tegrastats.log`, `preflight.csv`, `records.jsonl` and
  `manifest.json`, the same files as a Stack A cell. The manifest records the config path, sha256 and full text.
- The old run is one repeat on a boot whose SM count was not recorded (before the 2026-11-30 finding); the new one is
  on mask 512 (20 SMs).

## Settings

- **Code:** PR #39 head `dc34a27` (merged into `deadline-harness` as `c0affc8`), copied to the Thor without `.git`.
- **Python:** `/data/projects/pulak/envs/lerobot/bin/python` (LeRobot 0.6.1, torch 2.10.0+cu130), with the tree
  on the import path (run from the tree's root).
- **Config:** `configs/stack_b.toml`, cell `smolvla-T1-repeat`: `lerobot/smolvla_base`, bfloat16, T = 1 s, 20 frames,
  3 warm-up frames (as `run_b1.py`).
- **Device:** mask 512, 120W, clock not pinned.
- **Raw cell:** `/data/projects/rohan/runs/stack-b-20sm/` on the Thor. Old run: `/data/projects/pulak/runs/b1-smolvla-latency-20261012-203731/`.

## Reproduce

```bash
/data/projects/pulak/envs/lerobot/bin/python -m harness.controller configs/stack_b.toml --cells smolvla-T1-repeat --runs-dir <dir>
uv run python -m harness.report /data/projects/pulak/runs/b1-smolvla-latency-20261012-203731
uv run python -m harness.collect <dir>/smolvla-T1-repeat-* -o results/2026-12-10-stack-b-smolvla-20sm
uv run python -m harness.compare results/2026-12-10-stack-b-smolvla-20sm > results/2026-12-10-stack-b-smolvla-20sm/command-output/compare.txt
```
