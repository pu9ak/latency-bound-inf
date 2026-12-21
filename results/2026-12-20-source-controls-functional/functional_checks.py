"""Qualify source-control workers on shared GPU; never use these timings as performance."""
import hashlib,json,os,subprocess,sys,time
from datetime import datetime,timedelta
from pathlib import Path
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4')
sys.path.insert(0,str(ROOT));from common import settings
import lease_guard
from prepare import config_text,SOURCES
if subprocess.run(['pgrep','-x','cuda-gdb'],capture_output=True).returncode==0:raise SystemExit('Debugger active')
root=ROOT/('functional-'+datetime.now().strftime('%Y%m%d-%H%M%S'));root.mkdir();(root/'configs').mkdir();(root/'cells').mkdir()
coord=Path('/home/pulak/Desktop/GPU_COORDINATION.md')
with coord.open('a') as f:f.write('\nCodex functional overlap '+datetime.now().astimezone().isoformat(timespec='seconds')+': qualifying actual source-control workers for both stacks and six monitor settings, plain CUDA only, port18418, no clocks or profiler. Small compute-load functional arm included. All timings excluded from performance. Bounded8minutes, owned cleanup only; coordination changes stop these checks.\n')
plan=dict(expected_coordination_sha256=hashlib.sha256(coord.read_bytes()).hexdigest(),lease_expires_at=(datetime.now().astimezone()+timedelta(minutes=8)).isoformat())
initial=settings();report=dict(scope='functional only; shared-host timings not eligible',performance_eligible=False,cases=[],initial_settings=initial)
try:
 for stack,load in [('A','none'),('B','none'),('A','compute'),('B','compute')]:
  job=dict(stack=stack,load=load,block=0,seed=20261221,arms=[],functional=True)
  for source in SOURCES:
   ident,text=config_text(stack,load,source,0)
   text=text.replace(str(ROOT/'runs'),str(root/'cells')).replace('warmup_frames = 3','warmup_frames = 1').replace('start_delay_s = 1.0','start_delay_s = 0.1').replace('frames = 10','frames = 1').replace('frames = 275','frames = 150').replace('co_runner_size = 4096','co_runner_size = 512').replace('co_runner_memory_mib = 512','co_runner_memory_mib = 16').replace('co_runner_pause_ms = 0.0','co_runner_pause_ms = 10.0')
   path=root/'configs'/(ident+'.toml');path.write_text(text)
   job['arms'].append(dict(source=source,config=str(path),config_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  path=root/f'{stack.lower()}-{load}.json';path.write_text(json.dumps(job,indent=2)+'\n')
  python='/data/projects/pulak/envs/lerobot/bin/python' if stack=='B' else str(REPO/'.venv/bin/python')
  env=dict(os.environ,PYTHONPATH=str(REPO)+':/home/pulak/Desktop/thor-harness-review/dataset-deps',HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',HF_HUB_DISABLE_XET='1')
  with path.with_suffix('.log').open('w') as log:code=lease_guard.run([python,'-u',str(ROOT/'run_block.py'),str(path)],log,env,REPO,plan,timeout=150)
  data=json.loads(path.with_suffix('.records.json').read_text())
  report['cases'].append(dict(stack=stack,load=load,returncode=code,complete=data['complete'],records=str(path.with_suffix('.records.json'))))
  (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
  if code or not data['complete']:raise RuntimeError('Functional case failed; retain all outputs')
finally:
 report['final_settings']=settings();report['clock_policy_unchanged']=initial==report['final_settings']
 report['gpu_processes_after']=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True)
 (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 with coord.open('a') as f:f.write('\nCodex functional overlap done '+datetime.now().astimezone().isoformat(timespec='seconds')+': source-worker checks ended; results preserved, clocks unchanged='+str(report['clock_policy_unchanged'])+'. No performance claim. Original Frameglass handoff rules remain.\n')
 print(root)
