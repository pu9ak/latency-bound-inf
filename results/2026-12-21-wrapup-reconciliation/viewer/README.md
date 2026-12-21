# Existing controller captures opened in the integrated viewer

The integrated checkout passed450 harness and visualizer tests. Headless Chromium opened both saved controller captures with no page errors. Stack A has5 requests with3,571 kernels each. Stack B has10 requests with13,631 kernels each. Every displayed kernel count matches its independently accepted original request audit. Both bundles retain the source run UUID and original records. No new GPU collection was needed.

These are **functional integration checks using background-observational captures**. They are not isolated performance measurements. The viewer retains busy-GPU warnings. Original campaign manifests did not declare a record schema version. The derived metadata explicitly leaves it null. Current production-controller schema tests pass; this does not retrospectively version the old campaign records.

The Stack A gap-based order split disagrees with timestamp matching. This warning is preserved. Timestamp matching assigns3,571 kernels to each of the five original audited requests, with zero kernels outside the request windows. Do not use the gap-based split as request identity.

Large SoC and GPU metric series are omitted from the display copy; the original SQLite traces remain unchanged on Thor. The display copy filters CUDA work by the measured engine PID. Original GPU context switches, including background clients, remain visible. These bundles do not validate device-counter accuracy or individual harness-sampler overhead. Original B queue deadlines remain in records.jsonl; the viewer is not given a fabricated constant B deadline.

## Open locally

From the repository root:

```bash
.venv/bin/python -m visualizer.serve --profiles results/2026-12-21-wrapup-reconciliation/viewer --port 18786
```

Open http://127.0.0.1:18786 and choose either capture. The browser script records the original Thor profiles path; change its profiles argument to this directory when reproducing from the public archive. Build scripts retain their original experiment paths. RAW.txt identifies original trace paths and SHA-256 hashes. The two bundle IDs match the original run manifests.
