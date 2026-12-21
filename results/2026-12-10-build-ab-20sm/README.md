# llama.cpp build A/B on the 20-SM boot: the head-72 flash-attention fix (2026-12-10)

**Question:** How much faster is a Stack A frame with llama.cpp `9d7b2d7` (CUDA flash-attention MMA kernels for
head sizes 40 and 72, upstream #30285) than with our build `bee2332`, and does the 12-SM fit
t(n) = 295 + 24,862/n ms predict the old build on 20 SMs?

**Answer (one repeat, old build run twice):** from [`command-output/compare.txt`](command-output/compare.txt)
and [`command-output/answers.txt`](command-output/answers.txt):

| cell | build | frame p50 (ms) | frame p99 (ms) | engine prefill mean (ms) | misses at D = T = 5 s |
|---|---|---|---|---|---|
| ab-old-T5 (03:15) | `bee2332` | 1534.3 | 1568.5 | 1398.9 | 0 / 60 |
| ab-new-T5 (03:21) | `9d7b2d7` | 788.3 | 822.7 | 650.3 | 0 / 60 |
| ab-old-T5 (03:27) | `bee2332` | 1536.9 | 1570.6 | 1399.1 | 0 / 60 |

- The new build halves the frame: 1.95x on frame p50, 2.15x on engine prefill. The time outside the engine is
  unchanged (about 136 ms), so it is now a larger share of the frame.
- The two old-build cells agree within 0.2%, so the boot did not drift between the cells.
- Answers: the new build gives the same keep/drop answer as the old build on 57 of 60 tiles (tiles 00046,
  00048, 00051 differ). The two old-build cells agree on 60 of 60.

**Scored against the prediction written before the run** ([`prediction.md`](prediction.md), sha256
`44594d918fedd9fc0911de997877fe838755abb862b811875542b42b19947778`, committed in `281f7a1` before the first cell):

| quantity | predicted | measured | verdict |
|---|---|---|---|
| old build frame p50 | 1538 ms (±5%) | 1534.3 ms | pass (−0.2%) |
| old build prefill | ~1400 ms | 1398.9 ms | pass |
| new build frame p50 | ~760 ms (700–820) | 788.3 ms | pass |
| misses at D = 5 s | 0 / 60 each | 0 / 60 each | pass |
| same answers, new vs old | ≥ 58 of 60 | 57 of 60 | **miss by one** |
| old repeat vs first old | within ±1% | +0.2% | pass |

The 12-SM constants predicted the 20-SM old-build frame to 0.2%. That is one boot change and one point,
not a general cross-boot result.

## Open points

- **Spread:** the coefficient of variation of the frame is 2.6–2.7% (old) and 5.3% (new), against 0.6–0.9% alone on
  the 12-SM boot. The fastest frames are about 130 ms below the median. Not yet explained (clock state, or the
  resident labmate process are the first candidates).
- **Answers:** the three tiles that change answer should be checked against reference labels before the configs
  switch to the new build.

## Settings

- **Code:** tree `281f7a1` (`deadline-harness` at `c469d13` + these configs and the prediction), copied to the
  Thor without `.git`, so `harness_commit` is empty in the manifests. The same commit is `cc58706` on
  `deadline-harness` after the configs were rebased.
- **Configs:** [`configs/build_ab_old_20sm.toml`](../../configs/build_ab_old_20sm.toml) and
  [`configs/build_ab_new_20sm.toml`](../../configs/build_ab_new_20sm.toml): one alone container cell each,
  T = 5 s, D = T, 60 frames, 20 warm-up frames. Only `server_bin` differs. Order: old, new, old.
- **Builds:** `/data/projects/rohan/src/llama.cpp/build` (`bee2332`) and
  `/data/projects/rohan/src/llama.cpp-9d7b2d7/build` (`9d7b2d7`, same CMake options, plus
  `-DLLAMA_USE_PREBUILT_UI=OFF`; the web UI is not used). `test-backend-ops -o FLASH_ATTN_EXT -p hsk=72` on the
  new build: 897 OK, 0 failed, 113 type combinations not supported.
- **Device:** power-gating mask 512 (20 SMs), 120W, clock not pinned. A labmate process (OpenWAM,
  24.4 GB) was resident and listed in `co_tenants` for every frame; GPU load was 0–3% before the run.
  Do not compare these numbers with 12-SM runs on one SM axis.
- **Raw cells:** `/data/projects/rohan/runs/build-ab-20sm/` on the Thor.

## Reproduce

```bash
# On the Thor, from a copy of commit 281f7a1:
uv run python -m harness.controller configs/build_ab_old_20sm.toml
uv run python -m harness.controller configs/build_ab_new_20sm.toml
uv run python -m harness.controller configs/build_ab_old_20sm.toml
# Then:
uv run python -m harness.collect /data/projects/rohan/runs/build-ab-20sm/ab-* -o results/2026-12-10-build-ab-20sm
uv run python -m harness.compare results/2026-12-10-build-ab-20sm > results/2026-12-10-build-ab-20sm/command-output/compare.txt
python3 results/2026-12-10-build-ab-20sm/command-output/answers.py > results/2026-12-10-build-ab-20sm/command-output/answers.txt
```
