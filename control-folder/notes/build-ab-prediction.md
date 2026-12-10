# Build A/B on the 20-SM boot: prediction written before the run (2026-12-10)

Cells: `ab-old-T5` (llama.cpp `bee2332`), `ab-new-T5` (`9d7b2d7`, head-72 flash-attention fix), then
`ab-old-T5` again. Alone, container, T = 5 s, D = T, 60 scheduled frames, 20 warm-up frames.
Boot: mask 512, 20 SMs, 120W, clock not pinned. A labmate process may be resident on the GPU.

Statistic: median client-side frame time (send to last byte), from `harness.report`.

| Quantity | Prediction | Source |
|---|---|---|
| Old build, median frame | **1538 ms** (pass if within ±5%: 1461–1615 ms) | 12-SM fit t(n) = 295 + 24,862/n ms (S4 rep1), at n = 20. A cross-boot extrapolation: the fit came from mask 17353. |
| Old build, median engine prefill | ~1400 ms | frame minus the ~138 ms host/transport share measured on 12 SMs (2371 frame vs 2233 prefill). |
| New build, median frame | **~760 ms, range 700–820 ms** [est] | ~70% of the frame is the head-72 attention kernel (efficiency memo); upstream reports 3–4.6x on that kernel: 0.3·1538 + 0.7·1538/s for s = 3 … 4.6. Low confidence: the 70% share was measured on 12 SMs and the upstream speed-up on other GPUs. |
| Misses at D = T = 5 s | 0/60 for every cell | Both frame times are far below 5 s. |
| Keep/drop answers, new vs old | identical on at least 58 of 60 frames [est] | Different kernels can change the arithmetic slightly; a one-token answer flips only near a tie. |
| Old repeat vs first old | medians within ±1% | CV was 0.6–0.9% alone on 12 SMs. |

If the old build is outside ±5%, the 12-SM constants do not carry across boots, and a and b must be
refitted per boot.
