"""Launch the collector and independent guardian outside the editor's session."""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from guardian import identity

parser = argparse.ArgumentParser()
parser.add_argument('directory', type=Path)
args = parser.parse_args()
root = args.directory.resolve()
source = Path(__file__).parent
repo = Path('/home/pulak/Desktop/latency-bound-inf-phase4')
env = dict(os.environ, PYTHONPATH=str(repo))
with (root/'campaign.log').open('x') as log:
    command = [str(repo/'.venv/bin/python'), '-u', str(source/'run_campaign.py'), str(root/'protocol.json')]
    runner = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                              env=env, cwd=repo, start_new_session=True, close_fds=True)
started = identity(runner.pid)
with (root/'guardian.log').open('x') as log:
    guard_command = [str(repo/'.venv/bin/python'), '-u', str(source/'guardian.py'), str(root), str(runner.pid), started]
    guard = subprocess.Popen(guard_command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=env, cwd=repo, start_new_session=True, close_fds=True)
metadata = dict(runner_pid=runner.pid, runner_start=started, guardian_pid=guard.pid,
                command=command, guardian_command=guard_command,
                source_sha256={name: hashlib.sha256((source/name).read_bytes()).hexdigest()
                               for name in ['run_campaign.py','run_block.py','common.py','lease_guard.py','guardian.py','launch_detached.py']})
(root/'launcher.json').write_text(json.dumps(metadata, indent=2)+'\n')
deadline = time.monotonic()+10
while not (root/'guardian-ready.json').exists():
    if time.monotonic() >= deadline or guard.poll() is not None or runner.poll() is not None:
        runner.send_signal(signal.SIGTERM)
        raise RuntimeError('Detached collector or guardian failed before readiness')
    time.sleep(.1)
print(json.dumps(metadata, indent=2))
