# Frontend controls: protocol and interrupted collection

This archive preserves an unfinished experiment. It contains **70 eligible requests per format**, not a completed 100-request comparison. No interim significance test has been run. The remaining three matched blocks require a new controlled GPU window.

| Check | Result | Evidence |
| --- | --- | --- |
| Native PNG decoder produces identical RGB pixels | 83/83 tiles pass | [Pixel hashes](native-pixel-equality.json), [decoder source](decode_check.cpp) |
| PNG row filters and inflated scanline bytes stay identical | 83/83 tiles pass | [PNG structure](png-structure.json), [check](png_structure.py) |
| Native component checks | 51 tests, 208 assertions, zero failures | [Output](native-component-tests.txt), [native patch](native-stage-hook.patch) |
| Complete, monitored matched blocks | Blocks 0–6: 70 requests per format | [Original progress](initial-resumed/progress.json) |
| Interrupted block | All 30 calls in block 7 excluded together; raw data retained | [Interruption audit](initial-resumed/interruption-audit.json) |
| Detached recovery protection | Three CPU-only subprocess checks pass | [Results](guardian-tests.json), [checks](check_guardian.py) |

The original collector disappeared without finalization. A session restart is suspected, not independently established. The final request ended 75.603 seconds after the last reference sample. We quarantine the whole affected matched block, including its monitored portion. No latency value determined this exclusion. The original progress file remains unchanged, including its stale `running` status. It is not evidence that a collector is still alive.

The reservation guard screened compute processes. Resident Xorg and GNOME graphics contexts existed. These runs therefore do not prove complete GPU exclusivity. [Screening scope](gpu-screening-scope.json) records the limitation. Reference streams and all attempted requests remain available.

## Frozen comparison

The [protocol](protocol-template.json) specifies ten fresh server starts, ten measured requests per format per start, a randomized format order, and two warmups per format. The period and experimental deadline are both 20 seconds. Requests use the same tiles, pixels, formatted prompt, and token counts.

The three formats are compressed PNG with base64, uncompressed PNG with base64, and uncompressed PNG with a private binary envelope. Recompression, input loading, base64 preparation, and request-body construction occur before this diagnostic's request interval. Server parsing, media handling, PNG decoding, inference, and response handling remain measured. This does not establish an application deadline from decoded input availability.

The primary metric is **native server process CPU time**, measured separately from Python client process CPU time. The two prespecified contrasts use exact paired-block label swaps and Holm correction. A significant corrected primary contrast permits a separate independent 100-request confirmation for the relevant formats. Do not pool sequential p-values. A sample p99 from 100 requests is not a precise population p99 estimate or an equivalence result.

The native stage patch records wall time and thread CPU time separately. The decoded-input engine boundary remains unchanged. Elapsed stages partition request time; CPU percentiles must not be added. Upload/framework and response/client intervals remain combined. Closing the arithmetic partition does not explain those mechanisms independently.

The [source accounting audit](vision-accounting/source-map.json) establishes that this build's reported `prompt_ms` includes vision encoding on the image-request path. Prompt timing starts before the image chunk is encoded and ends after prompt synchronization. CPU tokenization and preprocessing before slot processing remain outside that reported interval. The source excerpts refer to the private patched source and carry its SHA-256 hashes. This establishes the timer's scope, not a measured duration for each internal stage.

## Why the PNG control matters

Disabling DEFLATE compression changes the stored PNG bytes and file size. For these 83 tiles, it changes neither decoded pixels nor the inflated, filtered scanline stream. This isolates compressed storage from changes in image content or row filtering. The decoder still reconstructs PNG rows; uncompressed PNG does not remove that work. These static checks establish the control's validity. They do not establish a latency improvement.

## Reproduction and preservation

Use [build provenance](build-provenance.json), the [native patch](native-stage-hook.patch), and [protocol](protocol-template.json) to reproduce the private server build and run settings. The server checkout is based on the revision in the build provenance. `run_block.py` drives one matched block; `run_campaign.py` manages references and restoration. Recovery adds a detached ownership guardian without changing the per-request worker or measured native binaries. [The counter CLI build audit](counter-cli-build-audit.json) verifies that building the CLI did not alter those binaries.

From the repository environment on Thor:

```bash
.venv/bin/python results/2026-12-20-frontend-controls/png_structure.py
.venv/bin/python results/2026-12-20-frontend-controls/check_guardian.py
```

These scripts retain their original Thor paths for provenance. Use their original experiment directory for an exact local rerun. GPU collection requires a fresh reservation and an idle compute-process list. It is not started by either command above. The guardian checks have already run; their archived output is the recorded result.

[archive-index.json](archive-index.json) maps original paths to archive paths and records both SHA-256 hashes. The large host CPU reference stream is stored as deterministic gzip. Decompress it before using a JSONL reader. Model weights and compiled binaries are omitted; their hashes and source provenance are retained. All original data remain on Thor.

## Remaining work

Collect replacement blocks 7–9. Verify reference coverage and unchanged native binaries. Build an explicit accepted-data index without modifying the original attempts. Only then run `analyse.py` and `render.py`. Publish the CPU p99 table, process comparison chart, stage breakdown, repeat variation, and any permitted independent confirmation. The same-token-count text control remains outstanding. Preserve the unresolved transport and response costs.
