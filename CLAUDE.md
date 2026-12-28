# CLAUDE.md

@AGENTS.md

## Project

Thesis work on latency-bound inference: when an edge GPU is given a deadline, where does inference miss it,
why does its latency vary, and how much determinism can the GPU borrow before work must move to an FPGA.
Core questions: `control-folder/notes/core-questions.md`. Current plan: `control-folder/plans/system-setup-v1.md`.

Two use cases on one NVIDIA Jetson AGX Thor (JetPack 7, CUDA 13.2, `sm_110`, 122 GB unified memory):
- **Stack A:** Gemma 3 4B VLM labels satellite images, one image every T seconds.
- **Stack B:** pi0.5 / SmolVLA VLA policies on the LIBERO simulator.

## Current scope

`DESIGN.md` is the spec for Stack A: a fixed-rate frame stream through a depth-1 mailbox,
one-token keep/drop answers, miss rate at deadline D applied to the log afterwards.
Build order and gates are in DESIGN.md section 4; gate and experiment results go in `results/`.
Co-runners and power modes are later extensions; the config loader refuses cells that ask for them.
Stack B runs through the same controller from `configs/stack_b.toml` (policy, inputs, release schedule, deadline).
The older runners (`run_a1.py`, `run_b1.py`, `runner.py`) are gone: the controller runs both stacks (mailbox, control replay, and `schedule = "closed-loop"` throughput), and its SmolVLA repeat is `results/2026-12-10-stack-b-smolvla-20sm`.

## Layout

- `control-folder/` — notes, slides, plans. `DESIGN.md` at the root is the current spec.
- `harness/` — feeder and mailbox, engines, device sampling, controller, reporter, gate checker. Python 3.12.
- `configs/` — TOML cell matrices; every tunable lives here, not in code.
- `setup/` — scripts that build engines and envs, and cut Sentinel-2 tiles.
- `results/` — one folder per question: raw measurements as tidy CSV, figures, README (`results/README.md`).
- `visualizer/` — Frameglass: kernel-level frame profiles (nsys, later ncu) saved as bundles, a local viewer, a two-capture compare view and static reports; see `visualizer/README.md`.
- `scripts/` — standalone analyses that are not part of the harness, run as files (`python scripts/quantile_precision.py`).
- `archive/` — superseded documents kept for reference and not maintained (the Nov 2026 code review).
- Heavy artifacts never go in git. On the Thor they live under `/data/projects/rohan/{models,src,runs,tiles}`
  (`/data/projects/pulak/` is the colleague's tree: usable, not ours to change).

## Build and environment

- Python envs with `uv`, one env per stack, never shared. System pip is PEP 668 locked; do not `pip install --user`.
- Torch pin: `torch==2.10.0` from `https://download.pytorch.org/whl/cu130`.
- CUDA builds target `CMAKE_CUDA_ARCHITECTURES=110` / `TORCH_CUDA_ARCH_LIST="11.0"`.
- Docker only where NVIDIA ships the image (NGC, needs `docker login nvcr.io`).
- HF token at `~/.cache/huggingface/token` (`hf auth login`). Gemma 3 is gated.

## Running

```bash
uv run pytest && uv run ruff check && uv run ruff format --check     # local checks
uv run python -m harness.controller configs/gate1.toml --engine dummy  # gate 1, no GPU needed
uv run python -m harness.gate1 runs/gate1-T1-<timestamp>              # gate 1 checks
uv run python -m harness.controller configs/stack_a.toml --cells alone-T20 --max-minutes 90  # Stack A
uv run python -m harness.controller configs/space_multitenancy.toml --cells <ids> --check  # validate cells, run none (before an overnight run)
/data/projects/pulak/envs/lerobot/bin/python -m harness.controller configs/stack_b.toml --cells smolvla-T1-repeat  # Stack B
uv run python -m harness.controller configs/stack_b.toml --engine dummy  # Stack B, no GPU
uv run python -m harness.report <cell dir> [--figures DIR]            # quick look at one raw cell, printed
uv run python -m harness.collect <cell dirs...> -o results/<date>-<question>  # raw cells -> results folder
uv run python -m harness.compare results/<date>-<question>           # table + miss-rate curves from results
uv run python -m harness.sweep run configs/period_sweep.toml --figures DIR  # one cell per frame period T
uv run python -m harness.blocks configs/memory_isolation.toml g1 --submit  # queue a step of the memory-isolation experiment
uv run python -m harness.isolation settings configs/memory_isolation.toml  # after g1: is there an effect?; also table, curves, verdict, figure
gpuq submit --name NAME --minutes N -- COMMAND                       # queue any GPU job; `gpuq status`, `gpuq log ID -f`
uv run python -m visualizer.capture configs/space_multitenancy.toml --name alone  # profile 5 frames
uv run python -m visualizer.capture configs/stack_b.toml --cell smolvla-T1-repeat --name smolvla --python /data/projects/pulak/envs/lerobot/bin/python  # Stack B
uv run python -m visualizer.serve                                    # browse saved profiles
uv run python -m visualizer.compare <bundle A> <bundle B>           # two captures, B - A
uv run python -m visualizer.export --out DIR <bundles...>          # static report, opens offline
uv run python -m visualizer.adr CONFIG --into BUNDLE --cell CELL --frame 2 --kernel-regex RE  # address-trace replay (NVBit)
uv run python -m visualizer.lab run lab/<id>.toml                    # pre-registered lab trial (commit it first)
```

`test_sleep_until_wakes_on_time_after_a_long_wait` can fail on macOS (timer jitter); it is a Linux check.

Readability matters for `harness/` (reviewed and reused). `setup/` scripts only need to work.

## Conventions

- Every cell writes `manifest.json`, `records.jsonl`, `power.csv`, `gpu_util.csv`, `tegrastats.log` and `preflight.csv` into its own directory; a rerun gets a new directory, nothing is overwritten.
  `power.csv` holds power and GPU clock every 10 ms, and the memory clock when `memory_clock_interval_s` is set; readers accept older files without the clock columns.
  A cell skipped before its first frame has a `manifest.json` that says `"skipped"` (`gpu_busy` or `does_not_fit`). A busy-GPU skip, or a `does_not_fit` skip found by the check before the run, has no `gpu_util.csv` or `tegrastats.log`. A `does_not_fit` skip found when the cell's own MPS daemon starts comes after the preflight and the samplers, so it has `preflight.csv`, `gpu_util.csv` and `tegrastats.log`.
- File format follows the data: time series as CSV, one record per request as JSON lines, per-cell settings and facts in `manifest.json`.
- The controller exits 0 if every selected cell ran, 3 if it finished but skipped cells (GPU busy, out of time, or an MPS partition too big for this boot), 1 on an error. `--check` exits with the status a run would.
- Store raw measurements, never statistics. Cell directories and `results/` folders hold timestamps and samples; p50, p99, miss rates, energy are computed offline from them (`harness/report.py`), so any new statistic can be computed later. No `summary.json`, no derived fields in `records.jsonl`, no hand-typed numbers in tables.
- Every record carries engine, model, quant, power mode, co-tenant GPU processes at send time, and an `outcome` (`ok`, `overwritten`, `error`).
- The feeder never waits for the model. Frames fire on a monotonic clock into a depth-1 mailbox; a replaced frame is a miss.
- Stack A answers with one token (`max_tokens = 1`, temperature 0), so each request is pure prefill.
- tegrastats on JetPack 7 has no GPU clock or load; the clock comes from `/sys/class/devfreq/gpu-gpc-0/cur_freq`, load from `nvidia-smi`.

## Key design decisions

- The GPU is shared with labmates. Check `nvidia-smi --query-compute-apps` and `nvpmodel -q` before trusting any run.
- The GPU's SM count can differ from what the live `nvpmodel` mode says: on 2026-11-30 the Thor had 12 SMs, not 20, under 120W.
  The probable cause is the GPU power-gating mask, which is loaded at boot (not yet confirmed).
  Manifests record the mask in force and the one the next boot loads (`device.gpu_pg_mask`, `device.gpu_pg_mask_next_boot`), and partitioned cells record `gpu_sms`. Compare runs only with the same SM count.
- `gpuq` (`harness/gpuq.py`) runs one job at a time once the GPU has been free for a minute. While a job runs, or is next in line,
  the controller, the profiler and our agents' shells (a PreToolUse hook) refuse to start GPU work. It cannot stop a labmate's
  job: it waits for those, and records any that start during a job.
- Stack B's `worker` engine keeps a policy loaded between cells (`harness/engines/worker.py`, `harness/residents.py`); cells can put
  cameras on the CPU next to it (`[sensor]`), pin clocks and log DRAM traffic (`[device]`). See `configs/memory_isolation.toml`.
- Power mode and clocks need sudo (`nvpmodel`, `jetson_clocks`), which we have. Put the mode back after a run: the box is shared.
- Record both client-side and engine-side timings; the gap is the transport/queue/Python share of latency.
- Git push uses SSH (`git@github.com:pulak999/latency-bound-inf.git`); the HTTPS remote has no credentials.

## Tests

Unit tests under `harness/tests/` (`uv run pytest`), run locally. They do not use the GPU.
