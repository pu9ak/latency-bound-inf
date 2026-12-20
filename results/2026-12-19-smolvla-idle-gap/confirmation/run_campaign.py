"""Bounded GPU diagnostic; preserve failures and restore the observed clock policy."""
import csv,hashlib,json,os,signal,subprocess,threading,time
from datetime import datetime
from pathlib import Path
import lease_guard
from common import settings
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4');ROOT.joinpath('runs').mkdir(exist_ok=True)
plan=json.loads((ROOT/'protocol.json').read_text());state=dict(status='running',completed=[],start=datetime.now().astimezone().isoformat());refs=[];threads=[];owned=set();stop=threading.Event()
restore=Path('/home/pulak/.cache/lbi-l4t_dfs.conf');restore_hash=hashlib.sha256((ROOT/'clock-restore-original.conf').read_bytes()).hexdigest();initial=settings();(ROOT/'hardware-initial.json').write_text(json.dumps(initial,indent=2)+'\n')
clock_change_attempted=False
basecheck=lease_guard.check


def check(p):
    basecheck(p)
    if (ROOT/'unexpected-gpu-holder.json').exists():raise RuntimeError('Unexpected GPU holder; preserve partial results')
lease_guard.check=check


def clock_mode(mode):
    global clock_change_attempted
    check(plan)
    assert hashlib.sha256(restore.read_bytes()).hexdigest()==restore_hash,'Restore backup changed'
    command=['sudo','-n','/usr/bin/jetson_clocks']
    if mode=='default':command+=['--restore',str(restore)]
    clock_change_attempted=True
    p=subprocess.run(command,capture_output=True,text=True,timeout=30)
    with (ROOT/'clock-commands.jsonl').open('a') as f:f.write(json.dumps(dict(t=time.monotonic(),mode=mode,command=command,code=p.returncode,stdout=p.stdout,stderr=p.stderr,settings=settings()))+'\n')
    if p.returncode:raise RuntimeError('Clock command failed')
    now=settings()
    if mode=='default':assert now==initial,'Default policy not restored'
    else:assert now['/sys/class/devfreq/gpu-gpc-0/min_freq']==now['/sys/class/devfreq/gpu-gpc-0/max_freq'],'GPU not pinned'


def stream(name,command):
    p=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True);refs.append(p)
    def read():
        with (ROOT/('reference-'+name+'.jsonl')).open('w') as f:
            for line in p.stdout:
                row=dict(t=time.monotonic(),line=line.strip());f.write(json.dumps(row)+'\n');f.flush()
                if name=='processes' and line.strip():
                    try:pid=int(next(csv.reader([line]))[0])
                    except (ValueError,IndexError):continue
                    if pid not in owned and Path(f'/proc/{pid}').exists():
                        (ROOT/'unexpected-gpu-holder.json').write_text(json.dumps(row)+'\n')
    t=threading.Thread(target=read,daemon=True);t.start();threads.append(t)


def run_job(job):
    check(plan);clock_mode(job['clock_regime']);jobpath=ROOT/'runs'/f"block-{job['block']:02d}-{job['clock_regime']}.json";assert not jobpath.exists()
    jobpath.write_text(json.dumps(job,indent=2)+'\n')
    env=dict(os.environ,PYTHONPATH=str(REPO)+':/home/pulak/Desktop/thor-harness-review/dataset-deps',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_XET='1')
    command=['/data/projects/pulak/envs/lerobot/bin/python','-u',str(ROOT/'run_block.py'),str(jobpath)]
    print('START',jobpath.stem,flush=True)
    with jobpath.with_suffix('.log').open('w') as log:rc=lease_guard.run(command,log,env,REPO,plan,timeout=180,on_start=owned.add)
    data=json.loads(jobpath.with_suffix('.records.json').read_text());state['completed'].append(dict(job=job,records=str(jobpath.with_suffix('.records.json')),returncode=rc,complete=data['complete']))
    (ROOT/'progress.json').write_text(json.dumps(state,indent=2)+'\n')
    if rc or not data['complete']:raise RuntimeError('Incomplete block; no silent replacement')
    assert all(len(a['records'])==job['target_requests_per_arm'] for a in data['arms'])
    print('DONE',jobpath.stem,flush=True)


def interrupt(sig,frame):raise KeyboardInterrupt('Campaign interrupted')
signal.signal(signal.SIGTERM,interrupt)
try:
    check(plan)
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip(),'GPU holder before start'
    from dataclasses import asdict
    from harness.preflight import check_gpu_load
    preflight=check_gpu_load(10,20,False)
    (ROOT/'preflight.json').write_text(json.dumps(asdict(preflight),indent=2)+'\n')
    if preflight.verdict!='pass':raise RuntimeError('GPU preflight is not quiet')
    stream('gpu',['nvidia-smi','--query-gpu=utilization.gpu,clocks.current.graphics,clocks.current.memory,temperature.gpu','--format=csv,noheader,nounits','-lms=100'])
    stream('processes',['nvidia-smi','--query-compute-apps=pid,process_name,used_gpu_memory','--format=csv,noheader,nounits','-lms=1000'])
    for job in plan['jobs']:
        if any(p.poll() is not None for p in refs):raise RuntimeError('Reference stream stopped')
        run_job(job)
    state['status']='initial-collection-complete'
except BaseException as exc:
    state['status']='stopped';state['error']=repr(exc);raise
finally:
    try:
        assert hashlib.sha256(restore.read_bytes()).hexdigest()==restore_hash
        if clock_change_attempted:
            p=subprocess.run(['sudo','-n','/usr/bin/jetson_clocks','--restore',str(restore)],capture_output=True,text=True,timeout=30)
            code,stdout,stderr=p.returncode,p.stdout,p.stderr
        else:code,stdout,stderr=0,'No clock change attempted',''
        final=settings();state['clock_restore']=dict(code=code,stdout=stdout,stderr=stderr,verified=final==initial,settings=final)
        assert code==0 and final==initial
    except BaseException as exc:state['clock_restore_error']=repr(exc)
    for p in refs:p.terminate()
    for p in refs:
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:p.kill();p.wait()
    for t in threads:t.join(timeout=2)
    state['end']=datetime.now().astimezone().isoformat();(ROOT/'progress.json').write_text(json.dumps(state,indent=2)+'\n')
    Path('/home/pulak/Desktop/GPU_STATUS_CODEX.md').write_text('# Codex issue4 status\n\n'+json.dumps(dict(status=state['status'],completed=len(state['completed']),restored=state.get('clock_restore',{}).get('verified',False)))+'\n')
    with Path('/home/pulak/Desktop/GPU_COORDINATION.md').open('a') as f:f.write('\nCodex GPU done '+state['end']+': issue4 initial collection '+state['status']+'; own jobs and references stopped. Clock restoration verified='+str(state.get('clock_restore',{}).get('verified',False))+'. No new GPU work without a fresh reservation.\n')
