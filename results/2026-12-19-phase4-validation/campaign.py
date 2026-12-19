"""Run the preregistered 100-request pilot. No automatic sample-size extension."""
import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).parent
REPO = Path('/home/pulak/Desktop/latency-bound-inf-phase4')
PILOT = ROOT / 'pilot'
plan = json.loads((PILOT / 'protocol.json').read_text())
assert plan['initial_requests_per_condition'] == 100
assert len(plan['jobs']) == 40
state = dict(start=datetime.now().astimezone().isoformat(), status='running', completed=[])
reference = []
readers = []


def save():
    (PILOT / 'progress.json').write_text(json.dumps(state, indent=2)+'\n')


def stream(kind, command):
    p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    reference.append(p)

    def read():
        with (PILOT / ('reference-'+kind+'.jsonl')).open('a') as f:
            for line in p.stdout:
                f.write(json.dumps(dict(t=time.monotonic(), line=line.strip()))+'\n')
                f.flush()

    t = threading.Thread(target=read, daemon=True)
    t.start()
    readers.append(t)


stream('gpu', ['nvidia-smi', '--query-gpu=utilization.gpu,clocks.current.graphics,clocks.current.memory,temperature.gpu', '--format=csv,noheader,nounits', '-lms=100'])
stream('processes', ['nvidia-smi', '--query-compute-apps=timestamp,pid,process_name,used_gpu_memory', '--format=csv,noheader,nounits', '-lms=1000'])
try:
    for job in plan['jobs']:
        cfg = Path(job['config'])
        python = '/data/projects/pulak/envs/lerobot/bin/python' if job['stack']=='B' else str(REPO / '.venv/bin/python')
        env = dict(os.environ, PYTHONPATH=str(REPO)+':/home/pulak/Desktop/thor-harness-review/dataset-deps',
                   HF_HUB_DISABLE_XET='1', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1')
        command = [python, '-u', str(ROOT / 'run_pilot_cell.py'), str(cfg)]
        entry = dict(job, start=datetime.now().astimezone().isoformat(), monotonic_start=time.monotonic(),
                     command=command, config_sha256=hashlib.sha256(cfg.read_bytes()).hexdigest())
        state['active'] = entry
        save()
        print('START',cfg.stem,flush=True)
        with cfg.with_suffix('.log').open('w') as log:
            p = subprocess.Popen(command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                rc = p.wait(timeout=600)
            except BaseException:
                os.killpg(p.pid, signal.SIGINT)
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.wait()
                raise
        if rc:
            raise RuntimeError(f'{cfg.stem} exited {rc}; inspect its log, do not replace the result silently')
        cpu = json.loads(cfg.with_suffix('.cpu.json').read_text())
        cell = Path(cpu['cell_directory'])
        manifest = json.loads((cell/'manifest.json').read_text())
        records = [json.loads(x) for x in (cell/'records.jsonl').read_text().splitlines()]
        valid = all(r['outcome']=='ok' and r['t_engine_submit'] is not None and r['t_engine_ready'] is not None for r in records)
        entry.update(cell_directory=str(cell), monotonic_end=time.monotonic(), complete=manifest['complete'],
                     measured_requests=len(records), valid=valid)
        state['completed'].append(entry)
        del state['active']
        save()
        print('DONE',cfg.stem,len(records),'requests',flush=True)
        if not manifest['complete'] or not valid:
            raise RuntimeError('Incomplete or invalid cell retained; stop before collecting further pilot data')
    state['status']='awaiting-prespecified-analysis'
except BaseException as exc:
    state['status']='stopped'
    state['error']=repr(exc)
    raise
finally:
    state['end']=datetime.now().astimezone().isoformat()
    save()
    for p in reference:
        p.terminate()
    for p in reference:
        try:
            p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
    for t in readers:
        t.join(timeout=2)
