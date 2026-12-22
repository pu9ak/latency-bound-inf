"""Stop only the owned job when the shared coordination document changes."""
import hashlib,json,os,signal,subprocess,time
from datetime import datetime
from pathlib import Path

COORD=Path('/home/pulak/Desktop/GPU_COORDINATION.md')


def check(plan):
    if hashlib.sha256(COORD.read_bytes()).hexdigest()!=plan['expected_coordination_sha256']:
        raise RuntimeError('GPU coordination changed; stop and review the new handoff')
    if datetime.now().astimezone()>=datetime.fromisoformat(plan['lease_expires_at']):
        raise RuntimeError('GPU lease expired; no new cells may start')


def descendants(root):
    processes={}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:
            stat=(path/'stat').read_text();parts=stat[stat.rfind(')')+2:].split()
            processes[int(path.name)]=(int(parts[1]),parts[19])
        except (OSError,ValueError):pass
    found={root}
    for _ in range(40):
        added={pid for pid,(parent,_) in processes.items() if parent in found}-found
        if not added:break
        found.update(added)
    return {pid:processes[pid][1] for pid in found if pid in processes}


def signal_same(pid,start,sig):
    try:
        stat=Path(f'/proc/{pid}/stat').read_text();parts=stat[stat.rfind(')')+2:].split()
        if parts[19]==start:os.kill(pid,sig)
    except (OSError,ValueError):pass


def run(command,log,env,cwd,plan,timeout=600,on_start=None):
    check(plan)
    p=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=cwd,start_new_session=True)
    if on_start is not None:on_start(p.pid)
    began=time.monotonic()
    try:
        while p.poll() is None:
            check(plan)
            if time.monotonic()-began>timeout:raise TimeoutError('owned cell exceeded its time allowance')
            time.sleep(1)
        # The launcher is gone. Clean any orphan left in its private group.
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        time.sleep(0.2)
        try:os.killpg(p.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        return p.returncode
    except BaseException:
        owned=descendants(p.pid)
        try:os.killpg(p.pid,signal.SIGINT)
        except ProcessLookupError:pass
        for pid,start in owned.items():signal_same(pid,start,signal.SIGINT)
        try:p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            owned.update(descendants(p.pid))
        for pid,start in owned.items():signal_same(pid,start,signal.SIGKILL)
        p.wait(timeout=5)
        raise
