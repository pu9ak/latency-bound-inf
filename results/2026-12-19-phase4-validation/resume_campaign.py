"""Finish only the valid initial100; preserve excluded and interrupted attempts."""
import json,os,subprocess,threading,time
from datetime import datetime
from pathlib import Path
from lease_guard import check,run

ROOT=Path(__file__).parent;PILOT=ROOT/'pilot'
REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4')
plan=json.loads((PILOT/'resume-protocol.json').read_text())
state=json.loads((PILOT/'progress.json').read_text());assert state['status']=='prepared-resume'
state['status']='running-resume';refs=[];readers=[]


def save():
    (PILOT/'progress.json').write_text(json.dumps(state,indent=2)+'\n')
    Path('/home/pulak/Desktop/GPU_STATUS_CODEX.md').write_text(
        '# Codex phase4 status\n\n'+datetime.now().astimezone().isoformat()+'\n\n'+
        f"Status: {state['status']}. Completed eligible cells: {len(state['completed'])}/40.\n"+
        'Do not start GPU work until Codex GPU done appears in GPU_COORDINATION.md.\n')


def stream(kind,command):
    p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);refs.append(p)
    def read():
        with (PILOT/('reference-'+kind+'-resume.jsonl')).open('w') as f:
            for line in p.stdout:
                f.write(json.dumps(dict(t=time.monotonic(),line=line.strip()))+'\n');f.flush()
    t=threading.Thread(target=read,daemon=True);t.start();readers.append(t)


try:
    check(plan)
    stream('gpu',['nvidia-smi','--query-gpu=utilization.gpu,clocks.current.graphics,clocks.current.memory,temperature.gpu','--format=csv,noheader,nounits','-lms=100'])
    stream('processes',['nvidia-smi','--query-compute-apps=timestamp,pid,process_name,used_gpu_memory','--format=csv,noheader,nounits','-lms=1000'])
    for job in plan['jobs']:
        check(plan)
        if any(p.poll() is not None for p in refs):raise RuntimeError('reference monitor stopped')
        cfg=Path(job['config']);env=dict(os.environ,PYTHONPATH=str(REPO)+':/home/pulak/Desktop/thor-harness-review/dataset-deps',HF_HUB_DISABLE_XET='1',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
        command=[str(REPO/'.venv/bin/python'),'-u',str(ROOT/'run_pilot_cell.py'),str(cfg)]
        entry=dict(job,start=datetime.now().astimezone().isoformat(),monotonic_start=time.monotonic(),command=command,era='post-10:20-handoff')
        state['active']=entry;save();print('START',cfg.stem,flush=True)
        with cfg.with_suffix('.log').open('w') as log:rc=run(command,log,env,REPO,plan)
        if rc:raise RuntimeError(f'{cfg.stem} exited{rc}; preserve this attempt')
        cpu=json.loads(cfg.with_suffix('.cpu.json').read_text());cell=Path(cpu['cell_directory'])
        manifest=json.loads((cell/'manifest.json').read_text());records=[json.loads(x) for x in (cell/'records.jsonl').read_text().splitlines()]
        valid=all(r['outcome']=='ok' and r['t_engine_submit'] is not None and r['t_engine_ready'] is not None for r in records)
        entry.update(cell_directory=str(cell),monotonic_end=time.monotonic(),complete=manifest['complete'],measured_requests=len(records),valid=valid)
        state['completed'].append(entry);del state['active'];save();print('DONE',cfg.stem,len(records),flush=True)
        if not manifest['complete'] or not valid:raise RuntimeError('Invalid outcome; no silent replacement')
    assert len(state['completed'])==40
    state['status']='awaiting-prespecified-analysis'
    save()
    # These steps are CPU-only and never request additional inference samples.
    for script in ['analyse_pilot.py','render_results.py']:
        with (PILOT/(script+'.log')).open('w') as log:
            result=subprocess.run([str(REPO/'.venv/bin/python'),str(ROOT/script)],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,timeout=120)
        if result.returncode:
            state['postprocess_error']=script+' failed; raw collection remains complete'
            break
except BaseException as exc:
    state['status']='stopped-resume';state['error']=repr(exc);raise
finally:
    state['resume_end']=datetime.now().astimezone().isoformat();save()
    for p in refs:p.terminate()
    for p in refs:
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    for t in readers:t.join(timeout=2)
    with Path('/home/pulak/Desktop/GPU_COORDINATION.md').open('a') as f:
        f.write('\nCodex GPU done '+datetime.now().astimezone().isoformat(timespec='seconds')+
                ': resumed collection '+state['status']+'. Owned jobs and reference monitors have stopped. Analysis is CPU-only. No new Codex GPU job will start without a fresh handoff.\n')
