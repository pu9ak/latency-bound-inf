# Stack A latency variance on Thor

Across seven cells, the slowest ten frames had a median send-to-slot time **45–80 ms** above the fastest ten. Larger PNGs took longer to reach the slot (**Pearson r = 0.76–0.97**, calculated within each cell). Inference time also contributed to long frames, particularly during the CPU-only captures.

![PNG size versus pre-slot time and stage contribution for each repeat](figures/latency-variance.png)

## Where the CPU time went

| CPU-only repeat | Python fast / slow | llama-server fast / slow |
|---|---:|---:|
| 1 | 8.17 / 12.11 ms | 75.38 / 131.99 ms |
| 2 | 9.20 / 12.29 ms | 77.79 / 131.80 ms |

Each value is the median scheduled CPU time from client send to slot launch for ten frames. CPU time can overlap across processes. In both repeats, the server stacks show PNG decoding, base64 decoding and JSON parsing. Some native stacks have incomplete unwinds. Python prepared the JSON request bodies before warm-up.

![Fast and slow llama-server flame graphs for the send-to-slot interval](figures/pre-slot-flame-graphs.png)

| Capture | llama-server before slot | Python before slot |
|---|---|---|
| CPU only 1 | [Fast](figures/cpu-2-llama-server-fast-pre-slot.svg) / [Slow](figures/cpu-2-llama-server-slow-pre-slot.svg) | [Fast](figures/cpu-2-python-fast-pre-slot.svg) / [Slow](figures/cpu-2-python-slow-pre-slot.svg) |
| CPU only 2 | [Fast](figures/cpu-3-llama-server-fast-pre-slot.svg) / [Slow](figures/cpu-3-llama-server-slow-pre-slot.svg) | [Fast](figures/cpu-3-python-fast-pre-slot.svg) / [Slow](figures/cpu-3-python-slow-pre-slot.svg) |

The [figure directory](figures/) includes full-frame and combined CPU/CUDA captures. Flame graph widths show the share of CPU samples within each graph. The [sample counts](data/graph-samples.txt) and [scheduled CPU times](data/scheduled-cpu-summary.txt) give the absolute comparison.

## Verify the measurements

- The per-frame records on Thor contain all 280 observations. Frame latency is token receipt minus actual arrival. Send-to-slot ends at the server’s “processing task” log message. Slot-to-server-timing ends at its prompt timing message.
- The server log uses relative timestamps. The next request’s slot selection message repeats the preceding request’s absolute monotonic release timestamp. Pair it with the preceding release message to find the offset. The largest within-cell spread across those offsets was **0.159 ms**. The script validates the request count and task IDs before matching measured requests in order after warm-up.
- The [timing summary](data/timing-summary.csv) and [server stage summary](data/server-stage-summary.txt) give stage medians by quartile. The stacked bars use differences in means.

## Run conditions and reproduction

Harness revision [e26b952](https://github.com/pu9ak/latency-bound-inf/commit/e26b9525291759a51dbe20198188a0c9a2fbebb5). Thor in 120 W mode with GPU power-gating mask 512. Host serving with llama.cpp 9d7b2d7, Gemma 3 4B IT QAT Q4_0, OpenAI chat over HTTP/SSE and one output token. Each cell sent the first 40 real tiles from the same manifest after ten warm-up frames. Cadence and actual-arrival deadline were both 2 s. All 280 frames met their deadline.

Three unprofiled, two CPU-only and two CPU/CUDA cells completed. A quiet-GPU preflight attempt skipped before its first frame. GPU use between requests peaked at 97–98% in the CPU-only cells and 91% in the second CPU/CUDA cell. The first CPU/CUDA cell and all three baselines peaked at 1–2%. Background load changed across cells, so a controlled A/B would be needed to isolate profiler overhead. The first combined trace eventually finished exporting.

Start from configs/build_ab_new_20sm.toml at the tested revision. Set the run directory to the review bundle’s runs directory. Set host placement, 2 s cadence, 40 frames, ten warm-up frames and a 60 s preflight wait. Use an unused loopback port and unique cell IDs and output paths. The quiet-GPU preflight limit was 10%. The CPU-only cells and the adjacent baseline used 100% and logged GPU load.

From the harness checkout, set bundle to the absolute review bundle path and cell to the run ID in the saved TOML.

```bash
mkdir -p "$bundle/nsys-tmp"
export TMPDIR="$bundle/nsys-tmp"
export DEBUGINFOD_URLS=
# Baseline
.venv/bin/python -m harness.controller "$bundle/$cell.toml"
# CPU-only repeat with a separate config and cell ID
nsys profile --wait=primary --sample=process-tree --backtrace=dwarf --trace=none \
  --output="$bundle/$cell" .venv/bin/python -m harness.controller "$bundle/$cell.toml"
nsys export --type sqlite -o "$bundle/$cell.sqlite" "$bundle/$cell.nsys-rep"
```

For CPU/CUDA captures, use `--trace=cuda,nvtx,osrt`. The review bundle publishes aggregate timings and diagrams. Per-frame records, analysis scripts and raw traces are on Thor.

## Next checks

Keep Python for the harness. For #7, compare base64-in-JSON with a binary image path that preserves the decoded pixels and inference settings. Add timestamps to split the send-to-slot span and check vision encoder accounting with a matched image/text run.

For #15, the worst feeder delay here was 5.55 ms and run medians were 0.65–0.93 ms. The 2 s cells leave the near-deadline case open. A native feeder is worth testing if a trial under CPU load shows that wake-up jitter changes which frames get served.
