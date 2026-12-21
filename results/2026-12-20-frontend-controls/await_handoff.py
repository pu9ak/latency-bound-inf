"""Resume only after an acknowledged handoff or the observed owner's lease expiry."""
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).parent
REPO = Path('/home/pulak/Desktop/latency-bound-inf-phase4')
COORD = Path('/home/pulak/Desktop/GPU_COORDINATION.md')
SEEN_RESERVATION = 'Frameglass reservation 01:54 EST:'
OBSERVED_EXPIRY = datetime.fromisoformat('2026-12-20T04:54:00-05:00')
LATEST_START = datetime.fromisoformat('2026-12-20T06:00:00-05:00')
STATUS = ROOT/'handoff-wait-status.json'


def save(status, **kw):
    STATUS.write_text(json.dumps(dict(status=status, updated=datetime.now().astimezone().isoformat(), **kw), indent=2)+'\n')


def main():
    save('waiting-for-cpu-ready-and-gpu-handoff')
    failures = 0
    while True:
        now = datetime.now().astimezone()
        if now >= LATEST_START:
            save('blocked-no-safe-window', reason='No handoff or empty device before the bounded wait ended')
            return
        if not (ROOT/'cpu-work-complete.json').exists():
            time.sleep(2); continue
        text = COORD.read_text()
        anchor = text.rfind(SEEN_RESERVATION)
        if anchor < 0:
            save('blocked-coordination-history-changed'); return
        tail = text[anchor:].splitlines()[1:]
        if any(line.startswith('Frameglass reservation ') for line in tail):
            save('blocked-new-reservation', reason='A new owner reservation needs review; do not assume the old expiry')
            return
        handed_off = any(line.startswith('Frameglass GPU done ') for line in tail)
        if not handed_off and now < OBSERVED_EXPIRY:
            time.sleep(2); continue
        if subprocess.run(['pgrep','cuda-gdb'], capture_output=True).returncode == 0:
            save('waiting-for-debugger-exit'); time.sleep(5); continue
        try:
            answer = subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        except subprocess.TimeoutExpired:
            failures += 1
            if failures >= 3:
                save('blocked-device-query-timeouts'); return
            time.sleep(5); continue
        if answer.returncode:
            save('blocked-unreadable-gpu', stderr=answer.stderr); return
        if answer.stdout.strip():
            save('waiting-for-existing-compute-processes', processes=answer.stdout)
            time.sleep(5); continue
        if COORD.read_text() != text:
            continue
        # Model/server bytes must be identical to the original accepted blocks.
        build = json.loads((ROOT/'build-provenance.json').read_text())
        for filename, value in build['binaries'].items():
            if hashlib.sha256(Path(filename).read_bytes()).hexdigest() != value['sha256']:
                save('blocked-measured-binary-changed', filename=filename); return
        directory = ROOT/'initial-recovery'
        directory.mkdir(exist_ok=False)
        start = datetime.now().astimezone()
        with COORD.open('a') as file:
            file.write('\nCodex '+start.isoformat(timespec='seconds')+
                ': reserves a fresh bounded45-minute GPU window to complete the interrupted initial100-per-format study. '+
                ('Frameglass handoff acknowledged. ' if handed_off else 'The observed04:54 reservation expired; no debugger or compute process is present. ')+
                'Seven accepted blocks survive; original block7 is retained but quarantined for missing reference coverage. Blocks7-9 are collected now, without an interim statistical decision. Fixed platform clocks will be restored. Detached collector and independent guardian own cleanup. New coordination entries revoke collection; other processes will not be stopped.\n')
        plan = json.loads((ROOT/'protocol-template.json').read_text())
        plan.update(jobs=plan['jobs'][7:10], requests_per_arm=30, blocks=3, block_ids=[7,8,9],
                    combined_initial_target_per_arm=100, require_guardian=True,
                    expected_coordination_sha256=hashlib.sha256(COORD.read_bytes()).hexdigest(),
                    lease_expires_at=(start+timedelta(minutes=45)).isoformat(),
                    runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),
                    boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                    source_driver_change='Persisted ownership ledger and independent guardian; per-request worker and measured native binaries remain unchanged.',
                    prior_attempt='initial-resumed blocks0-6 eligible; entire block7 quarantined; all original raw data retained')
        (directory/'protocol.json').write_text(json.dumps(plan, indent=2)+'\n')
        result = subprocess.run([str(REPO/'.venv/bin/python'), str(ROOT/'launch_detached.py'), str(directory)],
                                cwd=REPO, capture_output=True, text=True, timeout=20)
        (directory/'launch-output.txt').write_text(result.stdout+result.stderr)
        save('recovery-launched' if result.returncode == 0 else 'recovery-launch-failed',
             directory=str(directory), returncode=result.returncode)
        return


if __name__ == '__main__':
    main()
