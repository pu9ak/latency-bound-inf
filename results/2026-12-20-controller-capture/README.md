# Controller capture integration: software milestone

The controller now writes a full run UUID, record schema version 1, schedule, clock, units, and field inventory. These changes are on `deadline-harness`. This directory preserves the capture adapter, independent audit checks, and a failed real-GPU attempt. **A successful controller capture opened in the viewer remains unverified.**

| Check | Evidence | Result |
| --- | --- | --- |
| Runtime identity and sampler endpoint | [Run identity validation](../2026-12-20-run-identity/harness-tests.txt) | 379 harness tests pass |
| Frame association, clock mapping, interval union, foreign PID handling | [Audit output](audit-tests.txt), [eight adversarial checks](test_audit.py) | Eight CPU-only checks pass |
| Real shared-GPU capture | [Capture log](a-functional-capture.log), [controller events](a-functional-events/controller-events.json), [cell artifacts](cells) | Failed before server readiness; no inference result |
| Capture opens in viewer with matching identity | Pending dedicated GPU retry | Not established |

The failed attempt used three scheduled Stack A frames, period 0.2 seconds, experimental deadline 20 seconds, and one warmup. CUDA initialization stalled before model readiness. The outer timeout ended the owned process tree. No foreign process was signalled. No platform clock settings changed. Concurrent profiler/debugger interaction is a hypothesis, not an established cause. Do not use this attempt for latency, profiling overhead, or deadline conclusions.

## Integration decisions

Use `deadline-harness` as the experiment base. Its actual controller owns releases, mailbox replacement, action queues, and terminal records. Analysis ports from main are already integrated; [#4](https://github.com/pu9ak/latency-bound-inf/issues/4) preserves their validation. Stack B uses the existing controller and policy adapter.

Keep old runners for historical reproduction. They are not substitutes for a controller run: a sequential capture client cannot reproduce mailbox overwrites. Do not delete them before historical commands and replacement captures are verified. Keep Frameglass development with its current owner. Use the pinned viewer dependency below for this adapter rather than importing an active worktree.

The applicable review decisions are: retain the controller's overload policy, expose the schedule, preserve raw outcomes, and use one experiment lifecycle. Preserve exact release/service tie behavior. In particular, an overwritten release can occur while the GPU serves an older request. That does not mean the overwritten request received GPU work.

## Capture and audit design

`controller_capture.py` wraps the actual send callbacks. It does not replace the scheduling functions. Markers carry the controller's frame ID, including gaps caused by overwrites. Warmups are not frame markers. All extra records are buffered until the run ends.

`build_bundle.py` checks marker identities against submitted records. It validates the Nsight session clock map using independent host timestamp brackets around NVTX calls. It counts overlapping kernel and transfer intervals once. It keeps CPU execution distinct from GPU event spans. Without scheduler traces, runnable delay and blocking remain unknown.

The original trace is retained. A viewer copy filters GPU events by the measured engine PID. The bundle records that filter and the original trace hash. Original request IDs survive in an explicit viewer-index mapping. All outcomes, including overwritten frames, remain in `records.jsonl`.

GPU context residency is reported separately from kernel event duration. Residency is not an SM-active hardware counter. Missing context-switch data remains unknown. A device-wide trace can include other tenants; their events must not silently become the measured tenant's work.

The viewer's displayed latency uses scheduled release through usable result. GPU matching uses the actual send window. Stack B refill deadlines remain individual queue cutoffs in the controller records, rather than an invented constant viewer deadline. Telemetry carries the same run UUID.

## Reproduction

Run the adapter from the repository root with its environment and `PYTHONPATH` set to the root. First compile the small NVTX bridge:

```bash
g++ -shared -fPIC -I/usr/local/cuda/include results/2026-12-20-controller-capture/nvtx_bridge.cpp -ldl -o /tmp/libcontroller_nvtx.so
.venv/bin/python -m pytest results/2026-12-20-controller-capture/test_audit.py -q
```

The next GPU retry must use fresh output directories, a dedicated reservation, and deferred collection. Launch the controller under `nsys launch --session-new=NAME --trace=cuda-sw,nvtx,osrt --sample=none --cpuctxsw=none`. Pass `--nsys-session NAME --trace-output PATH` to the adapter. It starts collection after engine readiness and warmup, before scheduled releases. It stops collection after the measurement endpoint and before engine cleanup. This deferred variant is prepared but not yet GPU validated. The startup-capture variant remains archived separately.

Obtain the viewer without changing the active Frameglass checkout:

```bash
mkdir -p /tmp/lbi-viewer-f5075b9
git archive f5075b91ff24900a232e62c63e470488dc174291 visualizer | tar -x -C /tmp/lbi-viewer-f5075b9
```

After a successful capture, export its SQLite trace and run `build_bundle.py --help`. Supply the controller event file, original SQLite trace, profiles directory, pinned viewer source, and viewer Python environment. Retain the `.nsys-rep` file separately. Open the produced bundle and compare frame IDs, UUID, schedule, telemetry, and terminal outcomes with the controller log.

## Remaining acceptance checks

Produce one successful Stack A controller capture. Open its bundle in the pinned viewer. Verify a common identity and matching log. Extend the profiling audit to real Stack A and Stack B frames, including typical and slow frames and any naturally overwritten releases. Then measure profiling overhead separately under #8 and verify counters under #9. The eight analytical checks establish software behavior only; they do not replace these hardware checks.
