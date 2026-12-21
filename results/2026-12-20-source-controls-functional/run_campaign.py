"""Bounded collection; revoke on coordination changes or an unknown GPU holder."""
import argparse
import csv
import hashlib
import json
import os
import signal
import subprocess
import threading
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import lease_guard
from common import settings
from guardian import identity

ROOT = Path(__file__).parent
REPO = Path('/home/pulak/Desktop/latency-bound-inf-phase4')
COORD = Path('/home/pulak/Desktop/GPU_COORDINATION.md')
BACKUP = Path('/home/pulak/.cache/lbi-l4t_dfs.conf')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('protocol', type=Path)
    args = parser.parse_args()
    plan = json.loads(args.protocol.read_text())
    directory = args.protocol.parent
    state = dict(status='running', completed=[], began=datetime.now().astimezone().isoformat())
    references, readers, owned = [], [], set()
    stop = threading.Event()
    initial, backup_hash, attempted = settings(), hashlib.sha256(BACKUP.read_bytes()).hexdigest(), False
    recovery = dict(runner_pid=os.getpid(), runner_start=identity(os.getpid()), owned=[],
                    initial_settings=initial, backup_sha256=backup_hash,
                    clock_change_attempted=False, finished=False)

    def recovery_save():
        temporary = directory/'recovery-state.json.tmp'
        temporary.write_text(json.dumps(recovery, indent=2)+'\n')
        temporary.replace(directory/'recovery-state.json')

    def register(pid, role):
        record = dict(pid=pid, start=identity(pid), role=role)
        recovery['owned'].append(record)
        if role == 'worker':
            owned.add(pid)
            recovery['active_worker'] = record
        recovery_save()
    recovery_save()
    (directory/'hardware-initial.json').write_text(json.dumps(initial, indent=2)+'\n')
    (directory/'clock-restore-original.conf').write_bytes(BACKUP.read_bytes())
    original_check = lease_guard.check

    def save():
        (directory/'progress.json').write_text(json.dumps(state, indent=2)+'\n')
        Path('/home/pulak/Desktop/GPU_STATUS_CODEX.md').write_text(
            '# Codex source-controls experiment\n\n'+json.dumps(state, indent=2)+'\n')

    def check(protocol):
        original_check(protocol)
        if (directory/'unexpected-gpu-holder.json').exists():
            raise RuntimeError('Unexpected GPU holder; preserve every partial record')
        if any(p.poll() is not None for p in references):
            raise RuntimeError('Reference monitor stopped')
    lease_guard.check = check

    def stream(name, command):
        p = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        references.append(p)
        register(p.pid, 'reference-'+name)

        def read():
            with (directory/('reference-'+name+'.jsonl')).open('w') as output:
                for line in p.stdout:
                    row = dict(t_ns=time.monotonic_ns(), line=line.strip())
                    output.write(json.dumps(row)+'\n'); output.flush()
                    if name == 'processes' and line.strip():
                        try:
                            pid = int(next(csv.reader([line]))[0])
                        except (ValueError, IndexError):
                            continue
                        known = set()
                        for root in tuple(owned):
                            known.update(lease_guard.descendants(root))
                        if pid not in known and Path(f'/proc/{pid}').exists():
                            (directory/'unexpected-gpu-holder.json').write_text(json.dumps(row)+'\n')
        t = threading.Thread(target=read, daemon=True)
        readers.append(t); t.start()

    def cpu_reference():
        with (directory/'reference-host-cpu.jsonl').open('w') as output:
            while not stop.is_set():
                row = dict(t_ns=time.monotonic_ns(), stat=Path('/proc/stat').read_text(),
                           loadavg=Path('/proc/loadavg').read_text(), processes={})
                for p in Path('/proc').iterdir():
                    if not p.name.isdigit():
                        continue
                    try:
                        raw = (p/'stat').read_text()
                        fields = raw[raw.rfind(')')+2:].split()
                        row['processes'][p.name] = dict(
                            comm=raw[raw.find('(')+1:raw.rfind(')')], utime=fields[11],
                            stime=fields[12], start=fields[19])
                    except (OSError, ValueError, IndexError):
                        pass
                output.write(json.dumps(row)+'\n'); output.flush()
                stop.wait(1)

    def interrupt(sig, frame):
        raise KeyboardInterrupt('Campaign interrupted')
    signal.signal(signal.SIGTERM, interrupt)
    try:
        check(plan)
        if plan.get('require_guardian'):
            deadline = time.monotonic()+10
            while not (directory/'guardian-ready.json').exists():
                if time.monotonic() >= deadline:
                    raise RuntimeError('No independent guardian; refuse to change clocks')
                time.sleep(.1)
        assert not subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True
        ).strip(), 'GPU is not empty at collection start'
        from harness.preflight import check_gpu_load
        preflight = check_gpu_load(10, 20, False)
        (directory/'preflight.json').write_text(json.dumps(asdict(preflight), indent=2)+'\n')
        if preflight.verdict != 'pass':
            raise RuntimeError('GPU preflight is not quiet')
        checks = []
        for line in BACKUP.read_text().splitlines():
            path, value = line.split(':', 1)
            if path.startswith('/root/'):
                checks.append(dict(path=path, skipped='fan setting; --fan is never used'))
                continue
            observed = Path(path).read_text().strip()
            checks.append(dict(path=path, saved=value, current=observed, match=value == observed))
        (directory/'restore-precheck.json').write_text(json.dumps(checks, indent=2)+'\n')
        if not all(r.get('match', 'skipped' in r) for r in checks):
            raise RuntimeError('Existing restore backup does not match the observed policy')
        attempted = True
        recovery['clock_change_attempted'] = True; recovery_save()
        answer = subprocess.run(['sudo', '-n', '/usr/bin/jetson_clocks'], capture_output=True, text=True, timeout=30)
        (directory/'pin-command.json').write_text(json.dumps(dict(
            returncode=answer.returncode, stdout=answer.stdout, stderr=answer.stderr, settings=settings()), indent=2)+'\n')
        if answer.returncode:
            raise RuntimeError('Clock pin failed')
        pinned = settings()
        assert pinned['/sys/class/devfreq/gpu-gpc-0/min_freq'] == pinned['/sys/class/devfreq/gpu-gpc-0/max_freq']
        stream('gpu', ['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,clocks.current.graphics,clocks.current.memory,temperature.gpu','--format=csv,noheader,nounits','-lms=100'])
        stream('processes', ['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits','-lms=1000'])
        cpu = threading.Thread(target=cpu_reference, daemon=True); readers.append(cpu); cpu.start()
        for job in plan['jobs']:
            check(plan)
            assert settings() == pinned, 'Hardware policy changed between blocks'
            jobpath = directory/'jobs'/f"block-{job['stack'].lower()}-{job['load']}-{job['block']:02d}.json"
            jobpath.parent.mkdir(exist_ok=True)
            assert not jobpath.exists(), 'Never overwrite an attempted block'
            jobpath.write_text(json.dumps(job, indent=2)+'\n')
            python = '/data/projects/pulak/envs/lerobot/bin/python' if job['stack'] == 'B' else str(REPO/'.venv/bin/python')
            command = [python, '-u', str(ROOT/'run_block.py'), str(jobpath)]
            env = dict(os.environ, PYTHONPATH=str(REPO)+':/home/pulak/Desktop/thor-harness-review/dataset-deps', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', HF_HUB_DISABLE_XET='1')
            state['active'] = str(jobpath); save()
            print('START', jobpath.name, flush=True)
            with jobpath.with_suffix('.log').open('w') as log:
                code = lease_guard.run(command, log, env, REPO, plan, timeout=job.get('timeout_s', 900), on_start=lambda pid: register(pid, 'worker'))
            records = json.loads(jobpath.with_suffix('.records.json').read_text())
            entry = dict(job=str(jobpath), records=str(jobpath.with_suffix('.records.json')), returncode=code, complete=records['complete'])
            state['completed'].append(entry); state.pop('active', None); save()
            recovery.pop('active_worker', None); recovery_save()
            if code or not records['complete']:
                raise RuntimeError('Incomplete block; no silent replacement')
            print('DONE', jobpath.name, flush=True)
        state['status'] = 'collection-complete'
    except BaseException as exc:
        state.update(status='stopped', error=repr(exc))
        raise
    finally:
        try:
            assert hashlib.sha256(BACKUP.read_bytes()).hexdigest() == backup_hash
            if attempted:
                answer = subprocess.run(['sudo','-n','/usr/bin/jetson_clocks','--restore',str(BACKUP)], capture_output=True, text=True, timeout=30)
                code, stdout, stderr = answer.returncode, answer.stdout, answer.stderr
            else:
                code, stdout, stderr = 0, 'No change attempted', ''
            final = settings()
            state['clock_restore'] = dict(returncode=code, stdout=stdout, stderr=stderr, verified=final == initial, settings=final)
            assert code == 0 and final == initial
        except BaseException as exc:
            state['clock_restore_error'] = repr(exc)
        stop.set()
        for p in references:
            p.terminate()
        for p in references:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill(); p.wait()
        for t in readers:
            t.join(timeout=3)
        state['ended'] = datetime.now().astimezone().isoformat(); save()
        recovery.update(finished=True, clock_restore_verified=state.get('clock_restore', {}).get('verified', False))
        recovery_save()
        with COORD.open('a') as f:
            f.write('\nCodex GPU done '+state['ended']+': source controls '+state['status']+'; owned jobs and references stopped. Clock restore verified='+str(state.get('clock_restore', {}).get('verified', False))+'. No new GPU work without a fresh reservation.\n')


if __name__ == '__main__':
    main()
