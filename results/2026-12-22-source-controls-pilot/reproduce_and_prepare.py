from pathlib import Path
import json,csv,collections,shutil,hashlib,itertools,random,sys
import numpy as np
REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4');ROOT=Path('/home/pulak/Desktop/issue8-source-controls-20261220');OUT=REPO/'results/2026-12-22-source-controls-pilot';groups=collections.defaultdict(list);blockvals={};rows=[];provenance=[]
state=json.loads((ROOT/'initial-measured-20261221/progress.json').read_text())
for entry in state['completed']:
 if not entry['complete'] or entry['returncode']:continue
 path=Path(entry['records']);data=json.loads(path.read_text());j=data['job'];dest=OUT/'raw'/path.name;dest.parent.mkdir(exist_ok=True);shutil.copyfile(path,dest);provenance.append(dict(source=str(path),archive=str(dest.relative_to(OUT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
 for c in data['cells']:
  cell=Path(c['directory']);m=json.loads((cell/'manifest.json').read_text());recs=[json.loads(x) for x in (cell/'records.jsonl').read_text().splitlines()];calls=c['client_calls'][m['warmup_frames']:];assert len(calls)==len(recs)==10
  key=(j['stack'],j['load'],c['arm']['source']);values=[x['process_cpu_ns']/1e6 for x in calls];groups[key]+=values;blockvals[key+(j['block'],)]=float(np.quantile(values,.99))
  target=OUT/'cells'/cell.name;target.mkdir(exist_ok=True,parents=True)
  for n in ['manifest.json','records.jsonl']:shutil.copyfile(cell/n,target/n)
  for rec,call in zip(recs,calls):rows.append(dict(stack=j['stack'],load=j['load'],source=c['arm']['source'],block=j['block'],req_id=rec['req_id'],controller_cpu_ms=call['process_cpu_ns']/1e6,main_thread_cpu_ms=call['main_thread_cpu_ns']/1e6,request_ms=(rec['t_usable']-rec['t_send'])*1000 if rec['t_usable'] else None,arrival_late_ms=(rec['t_arrival']-rec['t_scheduled'])*1000,outcome=rec['outcome'],deadline=rec['deadline'],usable=rec['t_usable'],input_id=rec['tile_id']))
assert len(rows)==960
summary=[]
for key,values in sorted(groups.items()):
 ref=(key[0],key[1],'device' if key[2]=='device-memory' else 'off');deltas=[blockvals[key+(i,)]-blockvals[ref+(i,)] for i in range(4)]
 summary.append(dict(stack=key[0],load=key[1],source=key[2],n=len(values),cpu_p50_ms=float(np.quantile(values,.5)),cpu_p99_ms=float(np.quantile(values,.99)),reference=ref[2],difference_in_observed_p99_ms=float(np.quantile(values,.99)-np.quantile(groups[ref],.99)),minimum_block_difference_ms=min(deltas),maximum_block_difference_ms=max(deltas)))
(OUT/'summary.json').write_text(json.dumps(dict(scope='Descriptive engineering pilot. No interim significance test, equivalence or population-p99 claim.',independent_starts_per_condition=4,predictions=960,robot_ticks=13200,conditions=summary),indent=2)+'\n');(OUT/'archive-index.json').write_text(json.dumps(provenance,indent=2)+'\n')
with (OUT/'requests.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Frozen, separately identified follow-up. No old primary result is rewritten.
sys.path.insert(0,str(ROOT));from prepare import config_text
QUEUE=ROOT/'focused-sampler';QUEUE.mkdir(exist_ok=False);(QUEUE/'configs').mkdir();(QUEUE/'runs').mkdir();rng=random.Random(20261222);orders=list(itertools.permutations(['off','device','device-100ms']));jobs=[]
for block in range(6):
 conditions=[(s,l) for s in ['A','B'] for l in ['none','compute']];rng.shuffle(conditions)
 for stack,load in conditions:
  job=dict(stack=stack,load=load,block=block,seed=20261222+block,arms=[],timeout_s=750 if stack=='A' else 360)
  for source in orders[block]:
   ident,text=config_text(stack,load,'off' if source=='off' else 'device',block);ident='focused-'+ident+'-'+source;text=text.replace(str(ROOT/'runs'),str(QUEUE/'runs')).replace('id = "source-', 'id = "focused-source-')
   if source=='device-100ms':text=text.replace('sampler_interval_s = 0.01','sampler_interval_s = 0.1')
   path=QUEUE/'configs'/(ident+'.toml');path.write_text(text);job['arms'].append(dict(source=source,config=str(path),config_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
  jobs.append(job)
plan=dict(status='queued',purpose='Focused engineering validation authorized after inspection of the original16-block pilot. Separate from original20-test confirmatory campaign.',seed=20261222,independent_starts=6,arms=dict(off='no device sampler',device='device sampler10ms',**{'device-100ms':'device sampler100ms'}),jobs=jobs,order='All six arm permutations occur once per workload/load condition.',unchanged='Same models, replay inputs, warmups, deadlines, co-runner settings and fixed references as original campaign.',outcomes=['CPU by controller, policy thread, native server and external reference/helper process where recorded; overlapping scopes kept separate','Request and release-to-usable latency, feeder delay and complete deadline/dispatch counts','Device sample count, gaps, missing fields, measurement-window coverage and observed clock freshness against existing100ms reference','Energy consistency across matched starts, not energy calibration or sub100ms transient fidelity'],claim_limits='Descriptive practical validation. No population p99 bound, equivalence or original-family significance claim. Report every start; do not stop on favorable effects.',counts='24 matched blocks,3 arms each;60 A images per arm/load;1650 B ticks per arm/load; observed refill and priming counts separate.',admission='Fresh coordinated GPU reservation, empty compute-process preflight, detached collector and independent restoration guardian. Unknown compute holders revoke collection.',analysis='New three-arm analysis required; do not invoke the original six-source analyser unchanged.')
(QUEUE/'protocol-template.json').write_text(json.dumps(plan,indent=2)+'\n');(QUEUE/'queue.json').write_text(json.dumps(dict(status='queued',protocol=str(QUEUE/'protocol-template.json'),supersedes='Uncollected remainder of old six-setting matrix; existing raw attempts and original claims preserved.'),indent=2)+'\n')
shutil.copytree(QUEUE/'configs',OUT/'focused-configs');shutil.copyfile(QUEUE/'protocol-template.json',OUT/'focused-protocol.json')
print('Pilot saved; focused queue:',QUEUE)
