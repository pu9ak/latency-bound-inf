import json,os
from pathlib import Path
from lease_guard import run
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4')
plan=json.loads((ROOT/'pilot/resume-protocol.json').read_text())
command=['nsys','profile','--trace=cuda-sw,nvtx,osrt','--sample=process-tree','--cpuctxsw=process-tree','--capture-range=cudaProfilerApi','--capture-range-end=stop','--discard-environment=true','--output='+str(ROOT/'satellite-boundary'),'/data/projects/pulak/envs/lerobot/bin/python','-u',str(ROOT/'trace_satellite.py')]
env=dict(os.environ,PYTHONPATH=str(REPO)+':/home/pulak/Desktop/thor-harness-review/dataset-deps')
with (ROOT/'satellite-trace.log').open('w') as f:rc=run(command,f,env,REPO,plan,timeout=300)
print('Satellite trace exit',rc)
raise SystemExit(rc)
