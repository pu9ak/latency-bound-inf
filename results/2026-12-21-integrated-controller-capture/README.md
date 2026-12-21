# Fresh integrated-controller capture: issue3 acceptance evidence

A real Stack A cell from integrated revision99b4f22 completed and opened in Chromium. Controller, marker audit, viewer metadata and telemetry use run UUID1572b566-60ba-4b1e-a782-1e4cc7790404. The original manifest records schema version1 and mailbox schedule. Three releases produce request0 and request2; request1 is overwritten. The viewer maps its two indices back to0 and2. The overwritten request has no submission marker.

![Fresh controller capture](viewer.png)

The independent NVTX bracket audit validates the host/trace clock map within a10microsecond bracket. All actual submissions have exactly one marker. The audit reports no identity or completion problems. Browser automation opens the bundle and sees both served frames with no page errors. The integrated test suite passed450 tests before this diagnostic. No production scheduling functions were replaced.

This is functional evidence, not an isolated timing comparison. Period0.2seconds and experimental deadline20seconds exercise mailbox replacement. All three terminal outcomes remain in records.jsonl. GPU context-switch data is explicitly unavailable. Hardware counter series were not collected. No platform clock policy changed. This capture cannot establish GPU scheduling attribution or profiler overhead.

## Collector correction

Nsight Systems2026.3 rejects --cpuctxsw on launch; launch now selects trace sources, while start selects CPU sampling/context options. The first attempt failed before inference and remains archived. The second attempt reached readiness but nsys start returned SIGSEGV with GPU context-switch collection requested. The third attempt disabled that optional source and completed. No global driver restriction or privileged helper whitelist changed. The cause of the Nsight crash remains unknown; the successful capture does not satisfy the missing-context requirement in issue9.

## Reproduce on Thor

The launch command and tested revision are in fresh-03/launch.json. run_fresh_capture_03.py records the bounded ownership guard and configuration. Compile the NVTX bridge with the command below, then adjust its absolute library path in the driver. Use a fresh attempt directory and a fresh coordination entry. Never overwrite the saved attempts.

```bash
g++ -shared -fPIC -I/usr/local/cuda/include nvtx_bridge.cpp -ldl -o /tmp/libcontroller_nvtx.so
```

The raw report and exported SQLite are in fresh-03/. The display copy, bundle, manifest, all terminal records, power/utilization samples and identity audit are included. Hashes are in sha256.json. Original source paths remain in provenance files; when rebuilding from the archive, pass the local cell directory explicitly with build_bundle.py --cell.

From the repository root, open the saved bundle without a GPU:

```bash
.venv/bin/python -m visualizer.serve --profiles results/2026-12-21-integrated-controller-capture/profiles --port 18786
```

The merge decisions remain: deadline-harness owns the experiment lifecycle; actual controller policies own release/overwrite behavior; legacy runners remain for historical reproduction. Main's analysis port is validated under issue4. Stack B support remains in the controller under issue6. Frameglass work was merged through remote merge f843ff9 and local integration merge9718bff. No Frameglass research task is taken over or closed here. User review controls issue closure.
