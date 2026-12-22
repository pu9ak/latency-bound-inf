"""Report actual single-mode energy without inventing a two-mode comparison."""
import csv,json,hashlib,math,subprocess
from pathlib import Path
import numpy as np
from harness.records import read_records
from harness.device import read_device_samples
from harness.analysis import DeviceTrace,workload_energy
ROOT=Path(__file__).parent;PILOT=ROOT.parent/'2026-12-22-source-controls-pilot';rows=[]
for file in sorted((PILOT/'raw').glob('*.records.json')):
 report=json.loads(file.read_text());j=report['job'];assert report['complete']
 for cell in report['cells']:
  if cell['arm']['source']!='device':continue
  folder=ROOT/'raw'/Path(cell['directory']).name
  if not folder.exists():folder=Path(cell['directory'])
  manifest=json.loads((folder/'manifest.json').read_text());assert manifest['complete'];records=read_records(folder/'records.jsonl');energy=workload_energy(manifest,records,DeviceTrace(read_device_samples(folder)))
  latencies=[(r.t_usable-r.t_origin)*1000 for r in records if r.deadline is not None and r.outcome=='ok' and r.t_usable is not None];scored=[r for r in records if r.deadline is not None];misses=sum(r.outcome!='ok' or r.t_usable is None or r.t_usable>r.deadline for r in scored)
  row=dict(stack=j['stack'],load=j['load'],block=j['block'],directory=str(folder),latency_scope='Scored requests only; robot priming excluded from latency, retained in workload energy and answer counts.',mode_before=manifest['power_mode_before'],mode_during=manifest['power_mode_during'],mode_after=manifest['power_mode_after'],median_release_to_usable_ms=float(np.median(latencies)),scored=len(scored),misses=misses,energy=energy,power_csv_sha256=hashlib.sha256((folder/'power.csv').read_bytes()).hexdigest());rows.append(row)
assert len(rows)==16
summary=[]
for stack in ['A','B']:
 for load in ['none','compute']:
  group=[r for r in rows if r['stack']==stack and r['load']==load];assert len(group)==4
  item=dict(stack=stack,load=load,starts=4,mode_names=sorted({r['mode_during'] for r in group}),inputs=sum(r['energy']['inputs_emitted'] for r in group),answers=sum(r['energy']['answers'] for r in group),misses=sum(r['misses'] for r in group),scored=sum(r['scored'] for r in group),median_run_latency_ms=float(np.median([r['median_release_to_usable_ms'] for r in group])),rails={})
  for rail in ['gpu','board']:
   values=[r['energy']['rails'][rail] for r in group];valid=all(v['energy_j'] is not None for v in values)
   item['rails'][rail]=dict(available=valid,total_energy_j=sum(v['energy_j'] for v in values) if valid else None,mean_power_w_range=[min(v['mean_w'] for v in values),max(v['mean_w'] for v in values)] if valid else None,energy_per_answer_j=sum(v['energy_j'] for v in values)/item['answers'] if valid and item['answers'] else None)
  summary.append(item)
current=subprocess.run(['nvpmodel','-q'],capture_output=True,text=True,timeout=10)
(ROOT/'energy.json').write_text(json.dumps(dict(current_query=dict(command=['nvpmodel','-q'],returncode=current.returncode,stdout=current.stdout,stderr=current.stderr),runs=rows,summary=summary,scope='Single recorded mode only. Whole-workload device/board energy includes idle gaps, co-runner and other host activity; it is not tenant-exclusive. GPU and board rails must not be added.'),indent=2)+'\n')
print(json.dumps(summary,indent=2))
