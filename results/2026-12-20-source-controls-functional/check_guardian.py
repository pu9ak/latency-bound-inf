"""Exercise parent-loss recovery without GPU work, clock writes or coordination edits."""
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import time
from datetime import datetime, timedelta
from pathlib import Path

from guardian import identity

SOURCE = Path(__file__).parent
PYTHON = '/home/pulak/Desktop/latency-bound-inf-phase4/.venv/bin/python'
results = []
for case in ('normal', 'parent-loss', 'wrong-start-protects-process'):
    with tempfile.TemporaryDirectory(prefix='lbi-guardian-') as temporary:
        root = Path(temporary)
        plan = dict(lease_expires_at=(datetime.now().astimezone()+timedelta(seconds=60)).isoformat(),
                    expected_coordination_sha256=hashlib.sha256(Path('/home/pulak/Desktop/GPU_COORDINATION.md').read_bytes()).hexdigest())
        (root/'protocol.json').write_text(json.dumps(plan))
        parent = subprocess.Popen([PYTHON, '-c', 'import time; time.sleep(60)'], start_new_session=True)
        child = subprocess.Popen([PYTHON, '-c', 'import time; time.sleep(60)'], start_new_session=True,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        actual = identity(child.pid)
        ledger = dict(clock_change_attempted=False, owned=[], finished=False)
        if case == 'normal':
            ledger.update(finished=True, clock_restore_verified=True)
        else:
            ledger['active_worker'] = dict(pid=child.pid, start=actual if case == 'parent-loss' else 'incorrect-start')
            ledger['owned'] = [ledger['active_worker']]
        (root/'recovery-state.json').write_text(json.dumps(ledger))
        with (root/'guardian.log').open('w') as log:
            guardian = subprocess.Popen([PYTHON, str(SOURCE/'guardian.py'), str(root), str(parent.pid), identity(parent.pid)],
                                        stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic()+5
            while not (root/'guardian-ready.json').exists():
                assert time.monotonic() < deadline
                time.sleep(.02)
            if case != 'normal':
                parent.kill(); parent.wait(timeout=5)
            guardian.wait(timeout=8)
            assert guardian.returncode == 0, (root/'guardian.log').read_text()
            result = json.loads((root/'guardian-audit.json').read_text())
            if case == 'parent-loss':
                child.wait(timeout=5)
                assert result['status'] == 'stopped-before-clock-change' and child.returncode != 0
            elif case == 'wrong-start-protects-process':
                assert child.poll() is None
            else:
                assert result['status'] == 'normal-completion' and child.poll() is None
            results.append(dict(case=case, passed=True, status=result['status']))
        finally:
            for process in (parent, child, guardian):
                if process.poll() is None:
                    process.terminate(); process.wait(timeout=5)
(SOURCE/'guardian-tests.json').write_text(json.dumps(dict(tested_at=datetime.now().astimezone().isoformat(),
    scope='CPU-only real subprocess tests. No GPU work, privileged command or coordination write.', cases=results), indent=2)+'\n')
print(json.dumps(results, indent=2))
