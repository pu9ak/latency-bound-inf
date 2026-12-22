# Issue9: frame attribution review

The sampler study is left at its current results for Pulak's decision. Its15-minute monitor is stopped. This report addresses GPU profiling verification using existing independently accepted traces, without a new GPU run.

![Frame timing](frame-timing.png)

| Stack / selection | Request | Release→usable | Engine | GPU event union | CPU measurement |
| --- | ---: | ---: | ---: | ---: | ---: |
| A / median observed | 1 | 1425.126 ms | 1339.524 ms | 140.073 ms | 47.973 ms |
| A / slowest observed | 4 | 1542.787 ms | 1468.037 ms | 148.821 ms | 46.146 ms |
| B / median observed | 6 | 279.175 ms | 278.132 ms | 68.194 ms | 266.507 ms |
| B / slowest observed | 1 | 284.672 ms | 284.134 ms | 68.661 ms | 277.819 ms |

CPU means native whole-process time inside the engine boundary for A, and policy-thread CPU for B. GPU event union includes kernels and copies counted once. These CPU and GPU intervals overlap the engine interval; they must not be added to the elapsed partition or subtracted as causal shares.

## Frame identity and selection

Select the median engine interval and maximum engine interval within each saved capture. Exclude B priming from selection. These are observed representatives, not population median or p99 estimates. A requests1 and4 each contain3571 recorded kernels. B requests6 and1 each contain13631. Counts agree with the original independent audits. All selected CPU counters match exactly one native boundary or contained policy call.

The separate fresh controller capture records three releases. Requests0 and2 have markers; request1 is overwritten and has none. Its clock map passes the independent NVTX bracket check. Those results are preserved under results/2026-12-21-integrated-controller-capture. An overwritten release can occur while the GPU serves an older request; that is not GPU work submitted for the overwritten request.

## What the accounting establishes

Release→send, send→engine submission, engine submission→ready and ready→usable form a disjoint elapsed partition. Kernel/copy event intervals are clipped to the same request and unioned, so overlapping GPU work counts once. The raw table also preserves kernel-only and copy-only unions, background context overlap, CPU counters and the request interval not covered by recorded GPU events.

The A engine intervals are1339.524 and1468.037ms, whereas recorded kernel/copy unions are140.073 and148.821ms. Native process CPU inside the engine boundary is47.973 and46.146ms. These measurements leave substantial elapsed time unresolved. They do not establish that this remainder is CPU execution, runnable delay, GPU scheduling or synchronization. Recorded GPU event spans are not hardware SM-active counters, and matching captured kernel counts does not independently establish complete physical GPU coverage.

The B engine intervals are278.132 and284.134ms; policy-thread CPU is266.507 and277.819ms. CPU can run while GPU work executes. These measurements cannot be combined into additive CPU/GPU causal fractions.

These are background-observational profiling captures. Their original clock-map acceptance is retained. Background contexts are not erased. Do not use them as isolated latency baselines. The fresh overwrite capture has no GPU context-switch data, so it cannot resolve scheduling.

## Other acceptance evidence and remaining check

The existing eight-start profiler comparison reports about4.355ms difference against1417.194ms baseline, with different clients and only two starts per mode. It does not approve every tracing source or establish a p99 bound. The original#8 results and current sampler pilot remain available for Pulak's review; no new sampler run is started here.

The existing unshared cold-alone reference round distinguishes attention and unary kernels: sampled memory-stall shares3.981% and82.195%, respectively. See results/2026-12-21-wrapup-reconciliation/counter-reference-audit.json. Warm replay estimates and aggregate MPS counters retain their documented limits.

What remains for#9 is a matched same-controller tracing-off/on comparison, particularly Stack B, and any stronger attribution of the unresolved elapsed intervals. Keep intrusive tracing and Nsight Compute replay separate from primary timing. Do not infer their acceptability from the limited overhead check.

## Reproduce

From the repository root, run `.venv/bin/python results/2026-12-22-profiling-review/audit_frames.py`. It uses the preserved PID-filtered display databases on Thor; original raw trace paths and record hashes are in audit.json and the earlier capture bundles' RAW.txt files. Raw CPU call files are copied in raw/. The script validates every selected request against original kernel counts, validates overwrite marker IDs and checks elapsed partition closure. No source capture was changed. No issue is closed.
