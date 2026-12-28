# Standalone deadline headroom on AGX Orin

Pilot on 2026-12-28, MAXN, dynamic clocks, one trial per workload. Full GPU without MPS, worker on CPUs 2–3. Used the configured workers, warmups, mailbox and controller.measure directly. No clock pinning, process monitor, bandwidth sampling or competing workload introduced. The host was shared. These runs measure feasibility only. Repeat on a quiet board before comparing platforms.

Headroom is deadline minus p99. Model percentiles use completed requests from scheduled release to usable output. Count unanswered releases as misses. The JSON summaries store median, p99 and maximum in ms. Individual requests are in the matching JSONL files.

| Workload | Period ms | Deadline ms | p99 ms | Headroom ms | Missed / scheduled |
|---|---:|---:|---:|---:|---:|
| OpenVLA-OFT BF16 | 400 | 400 | 1020.0 | −620.0 | 100/100 |
| Llama 3.1 8B Q4_0 | 1600 | 1600 | 893.6 | +706.4 | 0/25 |
| π₀.₅ | 500 | 200 | unavailable | unavailable | no requests |
| 14 camera streams | 33.33 | 33.33 | 22.50 | +10.83 | 0/1200 |

OpenVLA used synthetic observations and synchronized at each layer. 64 completed late and 36 were overwritten. Even the fastest send-to-usable interval was 617 ms. π₀.₅ loaded weights but could not initialize its tokenizer. The official google/paligemma-3b-pt-224 tokenizer was absent and Hugging Face denied the download. See pi05.log.

CPU cameras used predecoded 1080p frames on cores 4–11 at 30 Hz. Each period ends with the slowest stream. Skip the first 60 periods and measure the next 1200. No live decoding is included.

To reproduce from the repository root, copy the drivers into a fresh output directory. Run each separately. π₀.₅ requires the authorized tokenizer in the local cache.

```bash
out=$(mktemp -d)
cp results/2026-12-28-orin-headroom/{run,camera}.py "$out/"
export PYTHONPATH=.
.venv/bin/python "$out/run.py" oft
.venv/bin/python "$out/run.py" pi05
.venv/bin/python "$out/run.py" llama
.venv/bin/python "$out/camera.py"
```
