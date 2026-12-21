"""Freeze individual-source and planned-load arms before measurement."""
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).parent
REPO = Path('/home/pulak/Desktop/latency-bound-inf-phase4')
SOURCES = {
    'off': [], 'device': ['device'], 'device-memory': ['device'],
    'tegrastats': ['tegrastats'], 'gpu_util': ['gpu_util'], 'processes': ['processes'],
}
CHECKPOINT = '/home/pulak/.cache/huggingface/hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
BINARY = '/home/pulak/Desktop/issue12-corunner-20261219/gpu-co-runner'
SERVER = '/home/pulak/Desktop/issue7-llama-source/build-issue7/bin/llama-server'


def config_text(stack, load, source, block):
    ident = f'source-{stack.lower()}-{load}-{block:02d}-{source}'
    text = f'''stack = "{stack}"
[harness]
runs_dir = "{ROOT / 'runs'}"
monitors = {json.dumps(SOURCES[source])}
warmup_frames = 3
start_delay_s = 1.0
sampler_interval_s = 0.01
memory_clock_interval_s = {0.1 if source == 'device-memory' else 0.0}
preflight_window_s = 0.5
preflight_wait_s = 0.0
gpu_load_limit_pct = 10.0
'''
    if stack == 'A':
        text += f'''
[model]
name = "gemma-3-4b-it"
quant = "QAT Q4_0"
prompt = "Decide whether to keep or drop this satellite image for downlink. Drop it if it is mostly cloud or open water. Answer with exactly one word: keep or drop."
max_tokens = 1
labels = ["keep", "drop"]
[llama_server]
server_bin = "{SERVER}"
model = "/data/projects/rohan/models/gemma-3-4b-it-qat-q4_0/gemma-3-4b-it-q4_0.gguf"
mmproj = "/data/projects/rohan/models/gemma-3-4b-it-qat-q4_0/mmproj-model-f16-4B.gguf"
port = 18418
request_timeout_s = 120
[tiles]
dir = "/data/projects/rohan/tiles"
'''
    else:
        text += f'''
[policies.smolvla]
type = "smolvla"
checkpoint = "{CHECKPOINT}"
state_dim = 6
[policies.smolvla.cameras]
"observation.images.camera1" = [3, 256, 256]
"observation.images.camera2" = [3, 256, 256]
"observation.images.camera3" = [3, 256, 256]
[observations]
source = "so100"
'''
    text += f'\n[[cells]]\nid = "{ident}"\n'
    if stack == 'A':
        text += 'cadence_s = 5.0\ndeadline_s = 5.0\nframes = 10\n'
    else:
        text += 'policy = "smolvla"\nframes = 275\ncontrol = { hz = 30, chunk = 50, refill = 25, dim = 6, episode = 0 }\n'
    text += f'co_runner = "{load}"\n'
    if load != 'none':
        text += f'co_runner_bin = "{BINARY}"\nco_runner_size = 4096\nco_runner_memory_mib = 512\nco_runner_batch = 1\nco_runner_pause_ms = 0.0\n'
    return ident, text


def main():
    destination = ROOT/'configs'; destination.mkdir(exist_ok=True)
    (ROOT/'runs').mkdir(exist_ok=True)
    jobs = []
    rng = random.Random(20261221)
    # Block the four workload/load conditions before moving to the next fresh start.
    for block in range(10):
        conditions = [(s, l) for s in ('A', 'B') for l in ('none', 'compute')]
        rng.shuffle(conditions)
        for stack, load in conditions:
            arms = list(SOURCES); rng.shuffle(arms)
            job = dict(stack=stack, load=load, block=block, seed=20261221+block,
                       arms=[], timeout_s=750 if stack == 'A' else 360)
            for source in arms:
                ident, text = config_text(stack, load, source, block)
                path = destination/(ident+'.toml')
                if path.exists():
                    raise RuntimeError('Do not overwrite an existing protocol')
                path.write_text(text)
                job['arms'].append(dict(source=source, config=str(path), config_sha256=hashlib.sha256(text.encode()).hexdigest()))
            jobs.append(job)
    plan = dict(
        seed=20261221, initial_scheduled_frames_per_stack_a_condition=100,
        independent_starts=10, sources=SOURCES, loads=['none', 'compute'],
        primary='p99 controller process CPU time, individual source on minus its matched off reference; device-memory uses device as the reference',
        family='20 contrasts: 5 sources x 2 workloads x 2 load conditions; Holm family alpha0.05',
        test='exact two-sided paired-block label swaps, all1024 permutations; no interim decisions',
        advance_rule='Only a significant corrected primary contrast permits a separate100-request confirmation for the affected condition. No automatic doubling or pooled sequential p-value.',
        count_scope='A:100 scheduled images per condition. B:2750 dispatch ticks per condition, adaptive refill count reported as observed, not padded. Startup and subsequent refill scores reported separately.',
        rates=dict(device_s=.01, memory_clock_s=.1, gpu_util_s=.1, tegrastats_s=.1, processes_s=1.0),
        fixed_references='GPU utilization/frequency/temperature at100ms, process identities at1s, host CPU activity at1s and request CPU counters. Same references in every arm; observer effect is incremental relative to them.',
        cadence_scope='A uses the existing5s experiment period and D5s to compare monitor sources; it does not replace the approved representative20s satellite cadence. B replays the real SO100 action queue at30Hz.',
        lifecycle='One resident model per independent block; the same predecoded immutable inputs are prepared before all arms. Source order randomized. B RNG and policy state reset before each arm. Every cell uses the real controller and records its lifecycle variation.',
        validity='Preserve failures and unanswered requests. Do not report a matched-input CPU test if treatment changes which observations reach inference. Deadline/tick counts still include every scheduled item. Mark unevaluable comparisons explicitly.',
        jobs=jobs,
    )
    (ROOT/'protocol-template.json').write_text(json.dumps(plan, indent=2)+'\n')


if __name__ == '__main__':
    main()
