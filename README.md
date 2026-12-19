# latency-bound-inf

Deadline-miss measurements for edge inference on an NVIDIA Jetson AGX Thor.
The design is in `DESIGN.md`; the thesis notes and plans are in `control-folder/`.

Stack A: a 4-bit Gemma 3 4B VLM labels one satellite tile per frame on a fixed
cadence T, through a depth-1 mailbox, and the harness logs when each answer
arrived against the deadline. Stack B (robot policies, SmolVLA and pi0.5) runs
through the same controller, configured by `configs/stack_b.toml`, and uses the
same records and reporter.

## From SSH login to a running dummy cell

The dummy cell needs no GPU and runs anywhere, the Thor included.

```bash
git clone git@github.com:pulak999/latency-bound-inf.git ~/latency-bound-inf
cd ~/latency-bound-inf
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh   # ~/.local/bin
uv sync
uv run pytest -q                                           # ~5 s
uv run python -m harness.controller configs/gate1.toml --engine dummy   # ~4 min, 200 frames
uv run python -m harness.gate1 runs/gate1-T1-<timestamp>  # checks (a) to (d) of DESIGN.md gate 1
```

The cell's directory holds only what was measured: `manifest.json`, `records.jsonl`
(one line per frame), `power.csv` (power and GPU clock at 10 ms), `gpu_util.csv` and
`tegrastats.log`. Statistics and plots are computed afterwards and never written into it
(`harness.report <cell dir> --figures DIR` for a quick look).

## The real model

One-off setup on the Thor (llama.cpp for sm_110 plus the Gemma GGUF; needs `hf auth login`):

```bash
ROOT=/data/projects/rohan setup/a1_llamacpp.sh
```

Then, with the GPU otherwise idle (`nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv`):

```bash
uv run python -m harness.controller configs/stack_a.toml --cells alone-T20 --max-minutes 90
uv run python -m harness.report  /data/projects/rohan/runs/alone-T20-<timestamp>     # quick look, printed
uv run python -m harness.collect /data/projects/rohan/runs/alone-T* -o results/<date>-alone  # raw -> results/
uv run python -m harness.compare results/<date>-alone                                 # cells on one axis
```

Every tunable (prompt, token cap, cadences, frame counts, warm-up, paths) is in
the config file. Nothing numeric that affects a result lives in code. A cell that
asks for a co-runner or a power mode is refused until those are implemented.

## Tiles

Real inputs are Sentinel-2 L2A true-colour crops at 896x896 with their SCL band,
cut on any machine with internet and copied to the Thor:

```bash
uv run --group tiles python setup/tiles_sentinel2.py --out tiles --n-tiles 1000
rsync -a tiles/ jetson-thor:/data/projects/rohan/tiles/
```

If `[tiles] dir` in the config does not exist, synthetic noise images are used instead.

## Layout

- `harness/` — feeder and mailbox, engines (`llama_server`, `dummy`), device sampling,
  controller, reporter, cross-cell comparison, gate-1 checker, tests.
- `configs/` — cell matrices. `setup/` — build and data scripts.
- `results/` — one folder per question: raw measurements as CSV, figures, a README. See `results/README.md`.
- Runs live outside git: `/data/projects/rohan/runs/` on the Thor, `runs/` locally.

## Timing semantics

The [measurement contract](control-folder/notes/measurement-contract.md) lists
the included preparation costs and remaining measurement gaps. The
[engineering error budget](control-folder/notes/engineering-error-budget.md)
records approved soft research targets. These targets have not yet
been validated by isolated performance runs.

The [readiness review](control-folder/notes/harness-readiness.md) records the
remaining validation, intervention decisions and stopping rule. Shared-host
real-policy checks run the controller with `--functional`, for example
`uv run python -m harness.controller configs/stack_b_replay.toml --functional --runs-dir DIR`,
with the policy and dataset dependencies described below. They bypass the
idle-only preflight, always record `performance_eligible = false`, and must pass
their checks (`functional_checks` in the manifest) or the run exits 1.

For new controller runs, latency is `t_usable - t_scheduled`. A result at the
deadline is on time. Later results, overwritten frames, invalid replies and
errors count as misses. A late wake consumes part of the original budget.
Use the `complete` flag to exclude truncated cells. Records without
`timing = "scheduled"` retain their original arrival-to-reply convention.

| Timestamp | Event |
| --- | --- |
| `t_scheduled` | Planned release on the monotonic clock |
| `t_arrival` | Actual feeder wake |
| `t_send` | Handoff to the client |
| `t_last_token` | Last streamed content token or a returned action chunk |
| `t_usable` | Validated decision available or usable actions installed |

Stack A pre-encodes request bodies. It checks the trimmed answer against the
configured labels. Use the 20 s next-capture cutoff as an experimental
assumption. Report the 1.5 s stress case separately.

The controller keeps requests, process samples and control ticks in memory
during measurement. A separate thread queries GPU memory holders at one-second
intervals. After measurement, each send is matched to the most recent completed
query started within two seconds of that send. A missing `t_process_sample`
in a new run means unknown coverage. Inspect `process_monitor.samples` in the
manifest for query times, gaps and failures. Process presence alone cannot
establish GPU activity or exclusive access. Exclude shared or unverified hosts
from isolated performance comparisons.

## Robot action replay

Use `configs/stack_b.toml` for synthetic periodic request regression tests.
Use [the SO-100 configuration](configs/stack_b_replay.toml) for action replay.
This mode runs a simulated consumer and sends no commands to hardware.

The Thor policy environment needs LeRobot 0.6.1 with its dataset dependencies.
For the existing Thor installation you can add those dependencies in a separate
directory. Set the following variables in the repository root.

```bash
PY=/data/projects/pulak/envs/lerobot/bin/python
DEPS="$HOME/Desktop/thor-harness-review/dataset-deps"
uv pip install --target "$DEPS" --python "$PY" 'datasets>=4.8,<5' 'pyarrow>=21,<30' 'pandas>=2,<3' 'av>=15,<16' 'jsonlines>=4,<5' 'numpy==2.2.6' 'huggingface-hub==1.33.0'
PYTHONPATH="$DEPS" "$PY" -m harness.controller configs/stack_b_replay.toml --check
```

The check validates configuration. To run on an available Thor, omit
`--check`. Add `--engine dummy` for stand-in actions. The first replay may
download the pinned public dataset revision. It predecodes an episode prefix
before timing and checks frame indices, timestamps, task and six joint values.
The top and wrist cameras map to camera1 and camera2. The third camera is absent.

In a control cell, `frames` counts dispatch ticks. Tick zero primes the queue
and has no deadline. After dispatch the consumer requests one 50-action chunk
when at most 25 contiguous commands remain and the replay still needs actions.
Only one request can be outstanding. A prediction from observation i covers
ticks i+1 through i+50. The newest usable command wins each overlapping tick.
Expired slots cannot be filled retroactively. Invalid chunks leave the old
queue intact. An empty slot advances the clock and records a stall.

At 30 Hz with 25 commands left, the refill target is the last covered tick
(+833.33 ms). The first uncovered tick is at +866.67 ms. A refill at +850 ms
misses the target and can still prevent a stall. The report separates startup,
refill misses, empty ticks, nominal stall duration, dispatch lateness and
observation age. The manifest retains the actual commands and their source
observations under `control_ticks`. Use `harness.report` or `harness.compare`
for these variable deadlines. Replay does not measure closed-loop task success.
