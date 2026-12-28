# Which design decisions in the memory-isolation experiment have a source?

**Status:** Pulak approved the changes in the table below on 2026-12-24, and they are in the protocol, the config and the code. The rest of this note describes the design **before** them.

Audit, 2026-12-24, of `configs/memory_isolation.toml`, the harness code, the run manifests and the clip itself. Every quote is in [design-decisions-sources.csv](design-decisions-sources.csv) under the id shown as `id`; `python scripts/check_sources.py` on that file finds each one in the document it cites.

## Verdict

The request to the LLM, the camera rate and the camera deadline are published. **How the cameras are encoded, decoded and processed, how the model's GPU share is chosen, and every pass/fail threshold were chosen by Claude.** One model deadline (OpenVLA-OFT) was borrowed from a robot that our checkpoint does not match.

**I would not defend these to a reviewer:**

| # | Decision | What could flip | Evidence | Change |
|---|---|---|---|---|
| 1 | **Small keyframes, decoded on the CPU** | "the cameras meet their deadline alone" | Our encoder settings give 54 KB keyframes. Eleven real site cameras average 108–699 KB. One of them, decoded by our program, needs about 38 ms for its slowest frames, so half of all periods are missed at 30 streams **with no model running**. Claude chose the small keyframes because the original video's frames took 35 ms: the input was tuned to pass | Decode real footage with the hardware decoder, then process on the CPU |
| 2 | **The smallest GPU partition that meets the deadline** | "the cameras make the model miss" | It puts the model on the edge of missing, so any slowdown counts as misses | Report a larger partition too: 8, 12 and 20 SMs |
| 3 | **OpenVLA-OFT's 1.0 s deadline** | same | It assumes 25 actions at 25 Hz (`oft-aloha-chunk`); our checkpoint gives 8 (`oft-libero-chunk`) at LIBERO's 20 Hz (`libero-rate`), so 0.4 s | Use 0.4 s |
| 4 | **Brightness only, 30 streams** | "the model makes the cameras miss" | A normal OpenCV pipeline moves 53–60 MB per frame, ours about 23. NVIDIA's edge benchmark uses 1–14 streams (`vss-streams`) | 14 streams in colour, as approved: about 24 GB/s |
| 5 | **Dropping a model below 60% of the memory ceiling** | whether a model is tested at all | The direction is right: 145 GB/s of CPU copies (about half the peak) left camera frames unchanged and slowed a stand-in robot step by 11–26%. The number 60 has no source | Read the threshold from the G1 curve |

**Not weak after all: the bitrate.** Our 4 Mbit/s is inside the 1.9–6.1 Mbit/s (median 3.0) of 24 real recordings. From 2 to 20 Mbit/s, traffic per frame changes little (22–27 MB). Decoding time does grow: at 10 Mbit/s and above, 30 streams miss periods without any model.

**A caveat on 1, 4 and 5:** these runs used unpinned CPU clocks on a shared machine. Pinned clocks will make decoding faster, but not ten times less work per keyframe. Raw data: [results](../../results/2026-12-24-camera-design-sensitivity/).

**Not tested yet:** decisions 2 and 3 and the GPU half of 4 need the GPU. The new G1 covers them (queued).

## Protocol changes (1–5 made; 6 is open)

1. Cameras: 14 real-footage streams, colour conversion and motion on the CPU. Keep 30 software-decoded streams for the EdgePace comparison only. Hardware decoding kept 14 real streams at 30 fps here, with no dropped frames, and handed them to the CPU for about 6 GB/s of traffic. **But the decoder runs a GPU kernel for every picture**, found while building this. The main cells therefore replay pictures decoded before the run, and G1 checks the live decoder separately.
2. OpenVLA-OFT: period and deadline 0.4 s, on more than 8 SMs.
3. Report the LLM on 8 SMs and on all 20.
4. Drop the 60% rule. G1 now measures the effect directly, and the bend in its latency curve explains the result.
5. Next to the VLAs, robot cameras and robot CPU work: [plan](../plans/vla-robot-tests.md).
6. Measure what waiting for the GPU after every layer costs (see the ledger). This needs a code change.

## Ledger

Origin: **P** published for this use. **P≠** published for a different setup. **R** our reading of an unclear source. **M** measured here. **C** calculated. **O** Claude's choice, no source.

### Cameras

| Decision | Value that runs | Origin | Source or evidence | Real range | Defend? |
|---|---|---|---|---|---|
| Rate, deadline | 30 Hz, 33.3 ms | P | `edgepace-frame` | 10–60 Hz | yes |
| Streams | 30 | R | `edgepace-streams`: could also be 4 videos decoded several times | 1–14 (`vss-streams`); a site can have 38 cameras (`meva-cameras`) | only for the EdgePace comparison |
| Resolution | 1920×1080 | R | EdgePace gives 1080p for its other devices, not for Thor | 1080p in all 24 MEVA files | yes |
| Release | all streams at the same instant | R | `edgepace-frame` says "aligned frames" | network cameras are not aligned | yes; staggering changed little |
| What counts as a miss | any stream late | R | same; EdgePace does not define it | – | ask the authors |
| Footage | NVIDIA's sample car video, the same file for all streams, different start points | O | EdgePace replays indoor OpenEQA video | – | replace with MEVA |
| Codec | H.264 High | O | same as all 24 MEVA files | H.264, H.265 | yes |
| Bitrate | 4.0 Mbit/s | O | MEVA: 1.9–6.1 | 2–10 | yes |
| Keyframe interval | 60 frames | O | MEVA: 60 in all 11 cameras checked | 1–10 s | yes |
| **Keyframe size** | 54 KB (0.1 s rate buffer) | O | MEVA: 108–699 KB | as MEVA | **no** |
| **Decoder** | software, one thread per stream | O | EdgePace does not say. One hardware engine: 1,434 frames/s (`nvdec-rate`) | hardware in a designed system; CPU with plain OpenCV | **no** |
| **Colour** | none, brightness only | O | dropped so that 30 streams fit on 10 cores | colour for any vision model | **no** |
| Analysis | difference to last frame, threshold 15, four regions | P / O | "activity and motion statistics" and "four regions" are EdgePace's; the threshold is not | – | yes |
| Late frames | dropped when the next has arrived | O | the harness's rule for all inputs | – | yes |

### Models

| Decision | Value that runs | Origin | Source or evidence | Real range | Defend? |
|---|---|---|---|---|---|
| LLM, request, period | Llama-3.1-8B, 246 tokens in, every 1.6 s | P | `edgepace-request` | – | yes |
| Output | exactly 16 tokens | P | EdgePace says "at most 16" | 6–16 | yes |
| LLM deadline | 1.6 s | P | `edgepace-freshness`. The protocol wrongly calls it our choice | – | yes |
| Weights | 4-bit Q4_0 | R | `edgepace-q4`, stated for its comparison runs | – | yes |
| pi0.5 period | 500 ms | P≠ | `pi0-period`: pi0's 50 Hz robots | 533 ms on DROID (`droid-rate`, `droid-horizon`) | yes |
| pi0.5 deadline | 200 ms | P≠ | `pi06-deadline`: training limit of pi0.6 | 133 ms (VLASH code) to 500 ms (actions run out) | yes, with 500 ms beside it |
| Denoising steps | 5 | P | `rtc-steps`, `pi06-steps` | 5–10 | yes |
| pi0.5 checkpoint | LIBERO, two views and one empty slot | O | robots feed three (`pi05-cameras`) | – | yes: same compute |
| **OpenVLA-OFT timing** | 1.0 s | P≠ | see row 3 above | 0.4 s for this checkpoint | **no** |
| Model input images | random noise | O | – | camera frames | yes for timing; replace anyway |
| **Waiting after every layer** | in all arms, Llama and OpenVLA-OFT | O | so that capped and uncapped runs differ only in the pauses | standard engines do not wait | **not until its cost is measured** |

### Machine and controls

| Decision | Value that runs | Origin | Source or evidence | Defend? |
|---|---|---|---|---|
| Cores | 10 cameras, 2 model, 2 harness | O | EdgePace does not say | yes, if stated |
| Clocks, power | pinned at maximum, 120 W | O | for repeatability; real systems scale clocks | yes, if stated |
| **Partition** | smallest that meets the deadline at p99 | O | see row 2 above | **not alone** |
| Memory ceiling | 256 GB/s | M | results/2026-12-19-thor-memory-speeds | yes |
| DRAM counters | within 3% on known reads | M | GPU copies still to be checked on a quiet GPU (G1) | after G1 |
| Bandwidth–latency curve | pointer chase under load | P | `mess-method`; sizes and load levels are ours | yes |
| No-traffic controls | arithmetic with the same cores and busy time | P / O | EdgePace compares compute and memory loads; the programs are ours | yes |
| Cap mechanism | byte budget per 0.25 ms (CPU), pauses between layers (GPU) | O | the idea is published (BWLOCK++, Ripple); the design is ours | yes, as a prototype |
| Cap levels | 40–100, 20–45 and 60–120 GB/s | O | – | yes: G1 picks among them |

### Statistics and thresholds

| Decision | Value that runs | Origin | Source or evidence | Defend? |
|---|---|---|---|---|
| Runs | 60 s, 10 blocks, random order | C | detects one standard deviation with 80% power | after the pilot gives the spread |
| Smallest effect that counts | 1 percentage point | O | Ripple allows each CPU task 2% misses | restate against 2% |
| Control explains it | over half the effect | O | – | yes, if fixed beforehand |
| Cap works | removes over half the added misses | O | EdgePace's own cut on Thor: 78.1% | yes, if fixed beforehand |
| Cameras alone | under 0.5% missed | O | – | see row 1 |
| **Drop a model** | under 60% of the ceiling | O | see row 5 above | **no** |
| EdgePace check | 9.3%, accept 5–19% | C / O | 2.04% after a 78.1% cut; the band is ours | yes |
