# Thor checks for #35 and #29 on the 20-SM boot (2026-12-10)

**Question:** Does a container cell with no `[tenancy]` section serve frames (#35, PR #37), and does the split
serving engine / request client (#29, PR #40) run llama-server on the host and in a container: readiness,
streamed reply times, engine timings, process identity and cleanup?

**Answer:** yes. From [`command-output/compare.txt`](command-output/compare.txt), `requests.csv` and the manifests:

| cell | placement | `[tenancy]` | frames ok | frame p50 (ms) | engine prefill mean (ms) |
|---|---|---|---|---|---|
| chk-host-T5 | host | none | 20 / 20 | 1540.7 | 1410.1 |
| chk-container-T5 | container | none | 20 / 20 | 1555.6 | 1399.4 |

- Every record has `t_first_token`, `t_last_token` (streamed reply times) and `engine_prompt_ms` (engine timings).
- The manifests record `serving` (engine `llama`, client `openai-chat`, protocol `openai-chat-sse`), the client
  settings and `engine.command`.
- Our own server is in `co_tenants_excluded_pids` (host: 1 PID; container: the `docker run` client and the
  server's host PID) and never in `co_tenants`. The labmate's process is listed in all 40 records (`co_tenants.csv`).
- After the run, no `llama-server` process and no `lbi-` container was left on the Thor (checked with `pgrep`
  and `docker ps`).

## Settings

- **Code:** tree `281f7a1` (`deadline-harness` at `c469d13`, which contains #37 and #40, + the configs), copied
  without `.git`, so `harness_commit` is empty in the manifests.
- **Config:** [`configs/thor_checks_20sm.toml`](../../configs/thor_checks_20sm.toml): llama.cpp `bee2332`,
  T = 5 s, 20 frames each, no `[tenancy]` section.
- **Device:** mask 512 (20 SMs), 120W, clock not pinned, one resident labmate process. The `llama.cpp` build of
  `9d7b2d7` was compiling on the CPU during these cells, so the host-side times are not representative.
- **Raw cells:** `/data/projects/rohan/runs/checks-20sm/` on the Thor.

## Reproduce

```bash
uv run python -m harness.controller configs/thor_checks_20sm.toml   # on the Thor
uv run python -m harness.collect /data/projects/rohan/runs/checks-20sm/chk-* -o results/2026-12-10-thor-checks-20sm
uv run python -m harness.compare results/2026-12-10-thor-checks-20sm > results/2026-12-10-thor-checks-20sm/command-output/compare.txt
```
