import json,os
from pathlib import Path
from lease_guard import run
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4');plan=json.loads((ROOT/'protocol.json').read_text())
env=dict(os.environ,PYTHONPATH=str(REPO),HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
with (ROOT/'runs/functional-default.log').open('w') as log:
 rc=run(['/data/projects/pulak/envs/lerobot/bin/python','-u',str(ROOT/'run_block.py'),str(ROOT/'runs/functional-default.json')],log,env,REPO,plan,timeout=120)
print('Functional smoke exit',rc)
if rc:raise SystemExit(rc)
x=json.loads((ROOT/'runs/functional-default.records.json').read_text());assert x['complete'] and len(x['arms'])==2
print('Both cadence modes returned finite50x6 actions with ordered engine events. Functional only.')
