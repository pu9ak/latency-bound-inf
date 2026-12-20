# Nsight Compute on tenant 0's top kernel groups (#19 Step 3: E1, E2, E4; checks)

**Status: two rounds.** Each condition ran twice: round 1 at 04:13–04:30 (shared with yihan's GPU
job), round 2 at 06:48–07:01 (nothing else on the GPU). Side by side, with half the range:
[`command-output/spread.txt`](command-output/spread.txt).

**Question (#19 Step 3):** For tenant 0's top 10 kernel groups (Gemma 3 4B, one Sentinel-2 tile):
how much do they wait for memory, how far is each from its memory-only time, and do busy MPS
neighbours lower the L2 hit rate?

## Answer so far

In plain words: the vision encoder's big attention kernel (`flash_attn_tile`, about 3.2 s of the
4.3 s frame on 6 SMs) does arithmetic, not memory traffic: its warps wait for memory 4% of the time,
and its memory traffic alone would take 2.3 ms of its 46.6 ms. The encoder's small element-wise
kernels wait for memory most of the time (58–82%), but they are a small part of the frame. The
language model's kernels wait for memory more than the encoder as a whole: 19.0% against 8.5%,
weighted by time. With busy MPS neighbours the L2 hit rates fall, but under MPS Nsight Compute
counts every client, so those numbers are not tenant 0's own.

| Prediction | Observation (round 1) | Evidence |
|---|---|---|
| **E1** Alone, the vision encoder runs close to its expected time; memory adds less than 10%. | Yes for the kernel that is the encoder's time: `flash_attn_tile` 4.0% memory stalls in both rounds (an upper bound on memory's share), 46.6 and 47.8 ms measured against 2.3 ms expected from its bytes. The encoder as a whole, time-weighted: 8.5% and 8.6%. Its element-wise groups are memory-bound (58.6–82.2% stalls) but run 0.2–0.9 ms per launch. | [`ncu-memory.txt`](command-output/ncu-memory.txt) lines 4–13, 24, 76 and 82; [`spread.txt`](command-output/spread.txt) lines 1–12 |
| **E2** The language model and copy/convert kernels wait more for memory than the encoder. | Yes, time-weighted: language model 19.0% and 18.9%, encoder 8.5% and 8.6% (cold, alone, two rounds). Copy `cpy_scalar` 14.5% and 14.2%. Per kernel group the encoder's element-wise kernels wait the most (up to 82.2%). `mul_mat_vec_q` misses L2 95.7% and reads 127 GB/s from DRAM. | same, lines 76–77, 82–83 |
| **E4** Busy MPS neighbours lower the L2 hit rate; memory-bound kernels slow more. | **L2 half: not measurable with Nsight Compute under MPS.** With busy neighbours the two rounds disagree by up to ±36 points (`cpy_scalar` L2 hit 17.7% and 90.3%; `mul_mat_vec_q` memory stalls 17.3% and 53.8%), and two values were impossible (shown unknown). Under MPS ncu counts every client, and the neighbours run different work in each replay pass. Alone and with idle neighbours the rounds agree within ±0–1.6 points. **Time half:** yes, from the captures: [E4 row of 2026-12-18-memory-first-look](../2026-12-18-memory-first-look/README.md) (busy neighbours: small memory-bound groups +7–13%, attention +0.6%). Time-sliced neighbours, measured from inside tenant 0's own slices, do raise its DRAM traffic 4.1×: [2026-12-19-memory-e5-e6-overhead](../2026-12-19-memory-e5-e6-overhead/README.md). | [`spread.txt`](command-output/spread.txt) lines 13–36 |

**L2 hit rate in the two sharing modes (#43 "L2 comparison"), warm, busy neighbours:**
time-sliced (two repeats, `timeslice-busy-r1` 2026-12-19 07:08 and `timeslice-busy-r2` 2026-12-20
00:55 EST, application replay, no cache flush) against the 6-SM MPS partition (two repeats). Under
time-slicing tenant 0's L2 hit rates fall to the values it has alone with the cache flushed, in
both repeats: `k_bin_bcast` 20480×128 50.1% and 50.1% (alone, flushed 50.1%), `norm_f32` 0.0% and
0.2% (0.2–0.3%), `mul_mat_vec_q` 4.1% and 4.1% (4.3%), and `flash_attn_tile` 91.5% and 91.0%,
lower than flushed alone (97.0–97.1%): it loses data during the kernel too, not only before it. In plain words: when tenant 0 gets the GPU back, the neighbours' turns
have emptied the L2 of its data, so every turn starts cold; that is the 4.1× DRAM traffic measured
in its own time slices
([E5/E6](../2026-12-19-memory-e5-e6-overhead/README.md)). Memory stalls rise with it
(`k_bin_bcast` 78.0% against 58.6–61.8% alone). The MPS values do not repeat (above), so the two
modes can only be compared for direction. Scope: time-sliced, ncu's counters cover the GPU while
tenant 0's context holds it; a neighbour's turn can fall inside a long kernel
(`flash_attn_tile` took 47.6 ms in one repeat and 117.8 ms in the other: the kernel interval
includes whatever neighbour turns fall inside it). The two time-sliced repeats agree within
±0.3 points in L2 hit rate for all 10 kernel groups (memory stalls within ±3.3 points).
[`spread.txt`](command-output/spread.txt) lines 1–12 and 37–48.

**Checks (#19):**

- **Bytes from Nsight Compute against the kernel shapes** (cold, caches flushed): four groups
  within 0.1–0.6%, for example `unary_op_kernel` 141.17 MB against 4096 × 4304 f32 read and written,
  141.03 MB. `mul_mat_vec_q` moves 15.48 MB through L2 against its 14.75 MB weight matrix (+5.0%);
  its L2 misses (DRAM side) are 14.82 MB (+0.5%), so the extra traffic is L2 hits.
  [`bytes-check.txt`](command-output/bytes-check.txt) lines 1–6.
- **L2 misses estimated as sectors × (1 − hit rate)**, for a repeat without the miss counter:
  within −3.02% to +4.11% of the counter over the 20 cold launches (caches flushed), but off by
  −217% to +1,507% over the 30 warm launches, where the cache state changes between the replay
  passes that count hits and sectors ([`bytes-check.txt`](command-output/bytes-check.txt) lines
  8–59). So the estimate is used only for cold repeats: round 1's warm repeats, which lacked the
  counter, show their miss bytes and expected time as unknown ("?"); round 2 recorded the counter.

## How it was measured

- `visualizer.capture --ncu-into <bundle> --ncu-plan plan.json` (root, `ncu` 2026.1.1). One
  `llama-mtmd-cli` frame of tenant 0 per kernel group, inside the cell's tenancy, profiling exactly
  one launch of the group: [`plan.json`](plan.json) gives each group's launch number in that
  program, from an nsys trace of it (`visualizer/scripts/ncu_plan.py`).
- **cold** (`alone`): tenant 0 alone on the whole GPU (20 SMs, no MPS), kernel replay, caches
  flushed before each pass, full section set.
- **warm** (`idle`, `busy`): tenant 0 on its 6-SM MPS partition with two idle or busy neighbours.
  Under MPS ncu runs as `--mps control`, kernel replay without cache flushes: each pass sees the L2
  left by the previous pass of the same kernel and by the neighbours. So "idle" is an optimistic
  baseline, and every counter is device-wide (all MPS clients).
- Clocks not locked by ncu (`--clock-control none`, a shared GPU): each launch's own clock is in
  the table (972–1,386 MHz), and expected times use it.
- **Expected memory time** (a lower bound): L2 bytes at the Step 1 L2 read bandwidth, or L2-miss
  bytes at the Step 1 DRAM read bandwidth, whichever is longer, both measured for the launch's SM count
  (20 SMs: 1,418.7 and 256.0 GB/s; 6 SMs: 594.7 and 194.7 GB/s) and the L2 one scaled to the
  launch's clock. A first version scaled the 20-SM L2 figure linearly to 6 SMs; the 6-SM Step 1 run
  showed that wrong (42% of the bandwidth with 30% of the SMs), and the tables here use the
  measured points. Miss bytes count reads only.
- **Memory stall share** (an upper bound on memory's share of time): warps in long scoreboard,
  LG throttle, TEX throttle or drain, as a share of all warp states per issue cycle.
- Code: `visualizer/capture.py`, `visualizer/ncu.py`, `visualizer/scripts/ncu_memory.py`,
  `ncu_bytes_check.py` at `22c7aa3`–`b8a63b8` (this folder's commit).

## Files

| file | what |
|---|---|
| [`ncu-groups.csv`](ncu-groups.csv) | one row per repeat and kernel group: the raw ncu values used (time, clock, SMs, hit rates, sectors, stall ratios) |
| [`plan.json`](plan.json) | the launch plan: group, kernel name, launch number, part (encoder or language model) |
| [`repeats/`](repeats/) | per repeat: `repeat.json` (settings, targets, device), one `<group>.raw.csv` per group (ncu `--page raw --csv`), SHA-256 of the `.ncu-rep` files (on the Thor) |
| [`command-output/`](command-output/) | `ncu-memory.txt`, `bytes-check.txt`, `spread.txt` |

The `.ncu-rep` files stay on the Thor under
`/data/projects/rohan/profiles/<bundle>/ncu/<repeat>/`.

## Caveats

- Two repeats per condition: a range, not an interval.
- Round 1 ran while yihan's GPU job was on the GPU. Alone and idle, round 2 matches it within
  ±1.6 points, so that job did not move those values.
- Under MPS every counter, including stalls and bytes, covers all clients: the E4 numbers are not
  tenant 0's own. The cold, no-MPS repeat covers only tenant 0's context, apart from the time-slice
  case above.
- One launch per group in `llama-mtmd-cli`, not the server's own launches. `mul_mat_q` 6×256 is not
  launched by `llama-mtmd-cli` (a different prompt length) and has no row.

## Rebuild

```bash
R=results/2026-12-19-memory-ncu; P=/data/projects/rohan/profiles
uv run python visualizer/scripts/ncu_memory.py --csv $R/ncu-groups.csv \
    --weights results/2026-12-17-frameglass-gpu-sharing/captures/20261219-002803-fg-6sm-idle-pinned \
    $P/20261219-002803-fg-6sm-idle-pinned $P/20261218-145336-fg-6sm-busy-soc2 \
    $P/20261218-151118-fg-timeslice-busy-soc2 > $R/command-output/ncu-memory.txt
uv run python visualizer/scripts/ncu_spread.py $R/ncu-groups.csv > $R/command-output/spread.txt
uv run python visualizer/scripts/ncu_bytes_check.py $R/ncu-groups.csv > $R/command-output/bytes-check.txt
# a new repeat (root):
sudo .venv/bin/python -m visualizer.capture configs/frameglass_demo_20sm.toml --cell fg-n1-alone \
    --name alone-r2 --ncu-into $P/20261219-002803-fg-6sm-idle-pinned --ncu-mode cold --ncu-plan $R/plan.json
```
