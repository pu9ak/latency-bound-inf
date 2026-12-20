"""Independent bounded recovery for a detached collector and its owned processes."""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

from common import settings
from lease_guard import descendants, signal_same


def identity(pid):
    try:
        value = Path(f'/proc/{pid}/stat').read_text()
        fields = value[value.rfind(')')+2:].split()
        return None if fields[0] in ('Z', 'X') else fields[19]
    except (OSError, IndexError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('runner_pid', type=int)
    parser.add_argument('runner_start')
    args = parser.parse_args()
    root = args.directory
    plan = json.loads((root/'protocol.json').read_text())
    ledger = root/'recovery-state.json'
    known = {}
    audit = dict(guardian_pid=os.getpid(), runner_pid=args.runner_pid, events=[])
    (root/'guardian-ready.json').write_text(json.dumps(dict(pid=os.getpid(), start=identity(os.getpid())))+'\n')
    while True:
        if ledger.exists():
            state = json.loads(ledger.read_text())
            for item in state.get('owned', []):
                if identity(item['pid']) == item['start']:
                    known.update(descendants(item['pid']))
        else:
            state = {}
        alive = identity(args.runner_pid) == args.runner_start
        expired = datetime.now().astimezone() >= datetime.fromisoformat(plan['lease_expires_at'])
        if state.get('finished') and state.get('clock_restore_verified'):
            audit.update(status='normal-completion', ended=datetime.now().astimezone().isoformat())
            (root/'guardian-audit.json').write_text(json.dumps(audit, indent=2)+'\n')
            return
        if not alive or expired:
            break
        time.sleep(1)
    audit['trigger'] = 'lease-expired' if expired else 'collector-disappeared'
    if alive:
        signal_same(args.runner_pid, args.runner_start, signal.SIGTERM)
    worker = state.get('active_worker')
    if worker and identity(worker['pid']) == worker['start']:
        known.update(descendants(worker['pid']))
        signal_same(worker['pid'], worker['start'], signal.SIGINT)
    for item in state.get('owned', []):
        if item.get('role', '').startswith('reference-'):
            signal_same(item['pid'], item['start'], signal.SIGTERM)
    until = time.monotonic()+30
    while time.monotonic() < until:
        if ledger.exists():
            latest = json.loads(ledger.read_text())
            if latest.get('finished') and latest.get('clock_restore_verified'):
                audit.update(status='collector-handled-recovery', ended=datetime.now().astimezone().isoformat())
                (root/'guardian-audit.json').write_text(json.dumps(audit, indent=2)+'\n')
                return
        if not any(identity(pid) == start for pid, start in known.items()):
            break
        time.sleep(1)
    for pid, start in known.items():
        if identity(pid) == start:
            signal_same(pid, start, signal.SIGKILL)
            audit['events'].append(dict(action='kill-owned-process', pid=pid, start=start))
    if identity(args.runner_pid) == args.runner_start:
        signal_same(args.runner_pid, args.runner_start, signal.SIGKILL)
    time.sleep(1)
    coord = Path('/home/pulak/Desktop/GPU_COORDINATION.md')
    if hashlib.sha256(coord.read_bytes()).hexdigest() != plan['expected_coordination_sha256']:
        audit.update(status='ownership-changed-no-clock-write', limitation='Do not change another GPU owner\'s clock policy. Review the stored hardware state.')
    elif state.get('clock_change_attempted'):
        backup = Path('/home/pulak/.cache/lbi-l4t_dfs.conf')
        if hashlib.sha256(backup.read_bytes()).hexdigest() != state['backup_sha256']:
            raise RuntimeError('Saved restoration policy changed; refuse an unverified restore')
        answer = subprocess.run(['sudo','-n','/usr/bin/jetson_clocks','--restore',str(backup)],
                                capture_output=True, text=True, timeout=30)
        current = settings()
        audit.update(status='recovered', clock_restore=dict(returncode=answer.returncode,
                     stdout=answer.stdout, stderr=answer.stderr,
                     verified=answer.returncode == 0 and current == state['initial_settings'], settings=current))
        if not audit['clock_restore']['verified']:
            audit['status'] = 'clock-recovery-failed'
        with coord.open('a') as file:
            file.write('\nCodex GPU done '+datetime.now().astimezone().isoformat(timespec='seconds')+
                       ': independent guardian stopped owned jobs after '+audit['trigger']+
                       '. Clock restoration verified='+str(audit['clock_restore']['verified'])+'. Partial data preserved; no new GPU work without a fresh reservation.\n')
    else:
        audit['status'] = 'stopped-before-clock-change'
    audit['ended'] = datetime.now().astimezone().isoformat()
    (root/'guardian-audit.json').write_text(json.dumps(audit, indent=2)+'\n')


if __name__ == '__main__':
    main()
