# Frameglass functional checks (#43, #17 "Additional implementation checks")

Each check below was run on the Thor on 2026-12-19 and passed, except where stated. They check
that Frameglass's records mean what the viewer says; they are not timing measurements.

| #43 item or check | What was run | Result | Evidence |
|---|---|---|---|
| **Frame markers** (step 4) | SmolVLA (in-process worker), 3 traced frames; the worker writes NVTX ranges "frameglass frame <i>" | Frames matched by **marker**, 0 kernels outside every frame, agrees with the order-based split. llama-server captures (no markers) match by **time**: client send/finish on the trace clock (the E5 captures: 0 kernels outside, agrees with order). | [`markers/frame_match.json`](markers/frame_match.json) |
| **Attach** (step 5) | `--serve fg-svc`, then `--attach` twice (3 frames each), then `--stop` | Both attaches made bundles (frames matched by time) and the service survived each (same pid). **The stop failed**: `--stop` still required a config argument, so the service stayed on the GPU from 08:11 to 10:20 (idle after 08:23) and blocked one later test (see the perturbation README). Fixed in `e5e142a`: `--stop` needs no config. | [`attach/attach-check.log`](attach/attach-check.log), [`attach/*/bundle-summary.json`](attach/) |
| **OS scheduler records** (step 7) | attach 2 with `--os-scheduler` (unprivileged); then a 3-frame root capture with `--os-scheduler` | Unprivileged: **not collected**. nsys needs `perf_event_paranoid` ≤ 1 for CPU context switches and the Thor is at 2; the bundle now warns with nsys's own message. As root: 12 threads, 1,368 switches, 158–174 on-CPU intervals per frame, shown as their own lane, apart from GPU time slices. | [`scheduler/summary.json`](scheduler/summary.json), [`scheduler/unprivileged-attach-2.json`](scheduler/unprivileged-attach-2.json) |
| **Per-SM activity** (step 7) | timeline lane "SMs busy (estimate)" | Drawn from each launch's blocks and the assigned SMs, labelled an estimate (no per-SM counter exists). | viewer |
| **Harness telemetry** | attach 2 with `--device-samples`; then a harness cell from another run imported **twice** | 5 series of the capture's own samples overlaid (power, clocks, GPU load: same run, CLOCK_MONOTONIC, session start known). The imported cell gave 5 series, one per measurement after two imports, all kept separate: "another run". Unit tests cover the clock and session-start cases. | [`attach/attach-2/bundle-summary.json`](attach/attach-2/bundle-summary.json), `visualizer/tests/test_telemetry.py` |
| **Identity** | `identity.cu` as two processes of the same binary under one nsys trace: a producer, same-name same-shape consumers on two streams with an event wait, a freed buffer whose address is reused; then the same with step 3's marker dropped | Both processes: every expected launch found once, in its own process, on its stream; **0 records across processes**; X's address shows alloc, free, alloc and step 5 falls in its second generation. With the marker dropped, step 3's launch is **ambiguous** (3 expected launches share name and shape), not guessed. Which buffer a launch read is unknown from the trace (no kernel arguments). | [`identity/*/identity_report.json`](identity/) |
| **Display threshold** | the compare view at 0, 1, 10, 100, 1000 ms | 13 of 13 checks: no group below the threshold shown; groups whose per-launch change is below it but whose total is above it are shown; the deadline tiles do not depend on it; a +0.5 ms change of D is applied and shown at every threshold. It found a bug: D and frame times were shown rounded to 1 ms (fixed: 0.1 ms). | [`threshold/checks.json`](threshold/checks.json) |
| **Evidence** | the compare view with a kernel group that has Nsight Compute repeats | The group's L2 row shows the repeats' rate (97.2%, "2 separate runs"); the evidence launch reads "unknown: no counter recorded on this run". 14 of 14 browser checks. | [`evidence/checks.json`](evidence/checks.json) |
| **Publication** (step 8) | `visualizer.publish` to the repo's GitHub Pages, under `frameglass/` (the project site's own files untouched): https://pu9ak.github.io/latency-bound-inf/frameglass/ | 7 runs, 370 files, every one downloaded from the live site matching its SHA-256. An interrupted publish (stopped after the local commit) completed when run again; two publishes at once both landed (one push rejected, rebuilt, published on attempt 2); every earlier run's link resolves; republishing a changed folder under the same ID is refused (append-only). A deep link opens frame 2 with `flash_attn_tile` selected and names the launch (frame, CUDA correlation ID). Raw `profile.sqlite` / `.nsys-rep` (~1 GB each) are not published: they stay on the Thor, listed with SHA-256. | [`publication/`](publication/) |
| **Frame history** | the input-period page against the harness's own record logic | All frames of 8 cells agree (wait, service, overrun, miss counts). | [input period](../2026-12-19-input-period/README.md) |
| **Perturbation** | pre-registered; see its folder | Within tolerance on 2 rounds; round 3 invalid (the attach bug above); ncu arm not tested. | [perturbation](../2026-12-19-perturbation/README.md) |
| **Cache history** | pre-registered microbenchmark | Change point one step later than predicted (24–28 MiB). | [cache history](../2026-12-19-cache-history/README.md) |
| **L2 comparison** | ncu repeats with busy neighbours, MPS (2) and time-sliced (1) | Time-sliced: every turn starts cold (L2 hit rates at their flushed-cache values). MPS: not reproducible (device-wide counters). | [memory-ncu](../2026-12-19-memory-ncu/README.md) |

Raw traces stay on the Thor (`raw-files.sha256` where listed); bundles under
`/data/projects/rohan/profiles/` (`*-smolvla-markers`, `*-attach-1`, `*-attach-2`, `*-sched-root`)
and runs under `/data/projects/rohan/runs/` (`20261219-221749-identity`, `20261219-221752-identity-drop3`).

## Rebuild or run again

```bash
uv run python visualizer/scripts/identity_check.py --out DIR [--drop-marker 3]     # GPU, seconds
uv run --with playwright python visualizer/scripts/threshold_check.py REPORT A B --out DIR
uv run --with playwright python visualizer/scripts/browser_check.py REPORT A B --kernel K --out DIR
uv run python -m visualizer.capture CONFIG --serve svc            # then --attach svc --name N; --stop svc
sudo .venv/bin/python -m visualizer.capture CONFIG --cell fg-n1-alone --name N --os-scheduler
```
