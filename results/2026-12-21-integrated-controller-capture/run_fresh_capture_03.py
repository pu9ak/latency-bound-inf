import hashlib,json,os,subprocess,sys
from datetime import datetime,timedelta
from pathlib import Path
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4');SOURCE=Path('/home/pulak/Desktop/issue3-controller-capture-20261220');sys.path.insert(0,'/home/pulak/Desktop/issue7-stage-timing-20261219');import lease_guard
if subprocess.run(['pgrep','-x','cuda-gdb'],capture_output=True).returncode==0:raise SystemExit('Debugger active')
r=ROOT/'fresh-03';r.mkdir(exist_ok=False)
cfg=(SOURCE/'a-functional.toml').read_text().replace(str(SOURCE/'cells'),str(r/'cells')).replace('capture-a-functional','integrated-a-functional')
(r/'config.toml').write_text(cfg)
coord=Path('/home/pulak/Desktop/GPU_COORDINATION.md')
with coord.open('a') as f:f.write('\nCodex functional capture '+datetime.now().astimezone().isoformat(timespec='seconds')+': one fresh integrated-controller Stack A capture,3 releases, no clock changes, no hardware counters, software CUDA/NVTX tracing after warmup; GPU context-switch collection disabled and unavailable. Bounded4minutes, own port18431. Shared results functional only. No debugger observed; only owned processes are stopped. Write here to revoke.\n')
plan=dict(expected_coordination_sha256=hashlib.sha256(coord.read_bytes()).hexdigest(),lease_expires_at=(datetime.now().astimezone()+timedelta(minutes=4)).isoformat())
name='codexwrap'+datetime.now().strftime('%H%M%S');tmp=r/'nsys-tmp';tmp.mkdir()
command=['nsys','launch','--session-new='+name,'--wait=all','--trace=cuda-sw,nvtx,osrt',str(REPO/'.venv/bin/python'),str(ROOT/'controller_capture_no_contexts.py'),str(r/'config.toml'),'--out',str(r/'events'),'--nvtx-library',str(SOURCE/'libcontroller_nvtx.so'),'--functional','--nsys-session',name,'--trace-output',str(r/'profile')]
env=dict(os.environ,PYTHONPATH=str(REPO),TMPDIR=str(tmp),DEBUGINFOD_URLS='')
try:
 with (r/'capture.log').open('w') as log:code=lease_guard.run(command,log,env,REPO,plan,timeout=210)
 (r/'launch.json').write_text(json.dumps(dict(command=command,returncode=code,runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()),indent=2)+'\n')
finally:
 with coord.open('a') as f:f.write('\nCodex functional capture done '+datetime.now().astimezone().isoformat(timespec='seconds')+': fresh controller capture ended; no clock changes, raw outputs retained. No performance claim. No new GPU work without a fresh reservation.\n')
print(r)
