# Completed initial frontend comparison

| Format | Process | Median CPU (ms) | Observed p99 CPU (ms) |
| --- | --- | ---: | ---: |
| Original PNG + base64 | Python client | 1.921 | 2.832 |
| Original PNG + base64 | Native server | 103.554 | 124.102 |
| Uncompressed PNG + base64 | Python client | 2.497 | 3.346 |
| Uncompressed PNG + base64 | Native server | 119.386 | 128.903 |
| Uncompressed PNG + binary | Python client | 2.235 | 2.910 |
| Uncompressed PNG + binary | Native server | 55.699 | 62.268 |

| Native thread CPU stage | Original PNG + base64 p99 (ms) | Uncompressed + base64 p99 (ms) | Uncompressed + binary p99 (ms) |
| --- | ---: | ---: | ---: |
| PNG decoding | 30.675 | 18.237 | 18.358 |
| Request parsing | 17.642 | 24.818 | 0.896 |
| Chat and media handling | 37.689 | 47.278 | 1.293 |

| Prespecified server CPU p99 contrast | Difference (ms) | Holm p | Independent confirmation permitted |
| --- | ---: | ---: | --- |
| uncompressed-base64 minus compressed-base64 | 4.800 | 0.062500 | No |
| uncompressed-binary minus uncompressed-base64 | -66.635 | 0.003906 | Yes |

The uncompressed-base64 PNG decoder thread p99 changes by -12.438 ms relative to compressed-base64. The 83-tile checks establish identical decoded pixels and identical inflated scanline streams. The storage change replaces compressed DEFLATE blocks with stored blocks while retaining zlib framing and PNG row reconstruction. Whole-process CPU also includes inference submission and other native work; its p99 change must be read from its own measurement. The binary envelope changes JSON/base64 handling, rather than PNG pixels. These controls support stage attribution; they do not isolate every transport or scheduling effect.

These are observed sample percentiles from100 requests per format, not a population p99 bound or an equivalence result. CPU percentiles must not be added. Elapsed partition closure is arithmetic and does not resolve upload/framework or response/client mechanisms independently. GPU kernel active time is not measured here. Reported native prompt_ms includes vision encoding, as established by the source audit. Original blocks0–6 and recovery blocks7–9 form two collection eras with the same request worker and native binary bytes; the recovery driver adds a constant ownership guardian. All original attempts remain preserved, including the entire quarantined block7. Compute activity was screened; resident Xorg/GNOME graphics inactivity was not established. Do not describe this as proof of complete GPU exclusivity. The20-second experimental deadline starts at the diagnostic scheduled release; input preparation precedes that release. This does not establish the proposed decoded-input application deadline.

Deadline misses: Original PNG + base64: 0/100, Uncompressed PNG + base64: 0/100, Uncompressed PNG + binary: 0/100.

![CPU by process](initial-accepted-20261221/figures/cpu-by-process.png)

![Elapsed stages](initial-accepted-20261221/figures/outside-engine-stages.png)

![Decoder and process distributions](initial-accepted-20261221/figures/decoder-and-process-tails.png)

Raw records, independent-start summaries, elapsed stages, protocol, source hashes and reference coverage are preserved. Large reference streams use deterministic gzip; decompress them before JSONL analysis. Model weights and compiled binaries remain on Thor and are identified by hashes.

Reproduce from this directory in the repository environment:

```bash
../../.venv/bin/python analyse.py initial-accepted-20261221
../../.venv/bin/python render.py initial-accepted-20261221
```

The accepted index points to raw blocks by relative path. No interim p-value was used. A permitted independent100-request confirmation is a separate campaign and has not run. The same-token-count text control, fully independent transport/response attribution, and any required confirmation remain outstanding.
