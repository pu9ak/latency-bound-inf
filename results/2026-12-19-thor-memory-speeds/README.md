# Thor memory speeds: L1, L2 and DRAM latency and bandwidth (#19 Step 1, 2026-12-19)

**Question (#19 Step 1):** How fast is each level of the Thor GPU's memory? These numbers are the
yardstick for the memory views: a kernel's measured DRAM traffic means little without the
device's own limits.

**Answer.** Medians of 5 repeats at a pinned GPU clock of 1386 MHz and memory clock of 4266 MHz,
from [`command-output/summary.txt`](command-output/summary.txt):

| level | load latency (one thread, pointer chase) | bandwidth (all SMs, read) |
|---|---:|---:|
| L1 (chase 4–128 KiB, `ld.ca`) | 39.9–41.9 cycles, 28.9–30.3 ns | not measured |
| L2 (chase 512 KiB–16 MiB; `ld.cg` from 4 KiB) | 242.3–243.4 cycles, 174.9–175.7 ns | 1,406–1,451 GB/s (2–32 MiB) |
| DRAM (chase 64–512 MiB) | 716.3–758.4 cycles, 516.8–547.2 ns | 256.0 GB/s (1 GiB) |

In plain words:
- An L1 hit takes about 40 GPU cycles, an L2 hit about 6 times as long, and a DRAM access
  about 18 times as long.
- Reading from L2, all 20 SMs together get about 1.4 TB/s, 5.5 times the DRAM rate.
- DRAM read reaches 256 GB/s, 94% of the theoretical 273 GB/s (256-bit bus, 4266 MHz,
  double data rate). Copy reaches 232.2 GB/s (read + written bytes, 1 GiB).
- The latency rises at 32 MiB (630.3 cycles), the size of the L2, not above it. Part of a
  32 MiB buffer does not stay in the L2. Bandwidth falls between 32 and 64 MiB.
- L1 ends between 128 and 256 KiB (144.0 cycles at 256 KiB).

## On a 6-SM MPS partition (2026-12-19 06:46)

The same benchmark inside a 6-SM MPS partition (`--mps-sms 6`, partition verified by `lspart`),
clocks pinned the same way, from
[`command-output/summary-mps-6sm.txt`](command-output/summary-mps-6sm.txt) (raw:
[`mps-6sm/`](mps-6sm/)):

| | 6 SMs | 20 SMs | 6 / 20 |
|---|---:|---:|---:|
| L2 read, 32 MiB (GB/s) | 594.7 | 1,418.7 | 0.42 |
| DRAM read, 1 GiB (GB/s) | 194.7 | 256.0 | 0.76 |
| DRAM copy, 1 GiB (GB/s) | 231.2 | 232.2 | 1.00 |
| load latency L1 / L2 / DRAM (cycles) | 39.9 / 243.4 / 719.5–756.9 | 39.9 / 243.4 / 716.3–758.4 | same |

In plain words: one thread's latency does not depend on the partition. Bandwidth does, but not in
proportion: 6 SMs (30% of the SMs) get 42% of the L2 read bandwidth and 76% of the DRAM read
bandwidth. So the earlier assumption that L2 bandwidth scales linearly with SM count was wrong;
`visualizer/ncu.py` now uses these measured points for the expected memory time.

## How the run was made

- **Code:** [`visualizer/scripts/thor_memory_speeds.cu`](../../visualizer/scripts/thor_memory_speeds.cu)
  and [`thor_memory_speeds.py`](../../visualizer/scripts/thor_memory_speeds.py) at `ebb0e1b`
  (source SHA-256 in `meta.json`), built with `nvcc -arch=sm_110`.
- **Chase:** one thread follows a random cycle of 128-byte lines; `ld.ca` goes through L1 and
  L2, `ld.cg` through L2 only. Time from `clock64()` (cycles) and CUDA events (ns).
- **Stream:** all SMs read (or copy) a buffer of 1 MiB to 1 GiB; bandwidth = bytes / time.
- **Device:** Jetson AGX Thor, 120W power mode, GPU power-gating mask 512 (20 SMs), L4T R39.2.1,
  driver 595.78. Nothing else on the GPU (preflight peak 0%, `meta.json`).
- **Clocks:** `jetson_clocks --store`, then `jetson_clocks` pinned GPU 1386 MHz and memory
  4266 MHz; every row recorded 1386 MHz before and after. `jetson_clocks --restore` put the saved
  limits back (GPU 315–1386, memory 665–4266 MHz), checked in
  [`command-output/clock-pin-and-restore.log`](command-output/clock-pin-and-restore.log).
  The same pin also covered the capture `fg-6sm-idle-pinned` just before
  (`results/2026-12-17-frameglass-gpu-sharing`).

## Files

| file | what |
|---|---|
| [`thor_memory_speeds.csv`](thor_memory_speeds.csv) | one row per repeat: test, variant, size, cycles, ns, bytes or loads, clock before and after (raw) |
| [`meta.json`](meta.json) | device, preflight, clock limits, commit, source hash |
| [`command-output/summary.txt`](command-output/summary.txt) | medians per test and size (`--summary`) |
| [`mps-6sm/`](mps-6sm/), [`command-output/summary-mps-6sm.txt`](command-output/summary-mps-6sm.txt) | the same on a 6-SM MPS partition |

## Caveats

- One run of 5 repeats. The repeats agree closely (see the CSV), but there is no second session.
- Chase latency is for one thread with no other load; a busy kernel sees queueing on top.
- Clock pinning sets the CPU clocks too. Kernel measurements here do not depend on the CPU.

## Rebuild

```bash
M=results/2026-12-19-thor-memory-speeds
uv run python visualizer/scripts/thor_memory_speeds.py --summary $M/thor_memory_speeds.csv \
    > $M/command-output/summary.txt
# run again on a quiet Thor, clocks pinned (sudo), restored afterwards:
sudo jetson_clocks --store F && sudo jetson_clocks
uv run python visualizer/scripts/thor_memory_speeds.py --out /data/projects/rohan/runs --reps 5
sudo jetson_clocks --restore F
```
