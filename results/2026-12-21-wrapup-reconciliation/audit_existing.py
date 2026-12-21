"""Recompute existing profiler overhead; preserve shared-frame evidence and scope."""
import hashlib,importlib.util,json,statistics
from pathlib import Path
ROOT=Path(__file__).parent
FG=Path('/home/pulak/Desktop/latency-bound-inf-frameglass')
p=FG/'visualizer/scripts/overhead.py';spec=importlib.util.spec_from_file_location('existing_overhead',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
base=FG/'results/2026-12-19-memory-e5-e6-overhead/unprofiled'
paths=sorted(base.iterdir());runs=[m.controller_run(x) for x in paths if x.is_dir()]
for mode in 'BCD':
 for repeat in (1,2):
  matches=list(Path('/data/projects/rohan/profiles').glob(f'*-oh-{mode}-r{repeat}'));assert len(matches)==1
  paths.append(matches[0]);runs.append(m.capture_run(matches[0]))
assert len(runs)==8
for row in runs:
 row['median_ms']=statistics.median(ms for index,ms in row['frames'] if index>0)
 row['warm_frames']=sum(index>0 for index,_ in row['frames'])
groups={key:[r['median_ms'] for r in runs if r['mode']==key] for key in {r['mode'] for r in runs}}
baseline=statistics.mean(groups['unprofiled'])
summary={key:dict(runs=len(v),mean_run_median_ms=statistics.mean(v),minimum_run_median_ms=min(v),maximum_run_median_ms=max(v),difference_ms=statistics.mean(v)-baseline) for key,v in groups.items()}
files=[p]+[f/name for f in paths for name in ['meta.json','frames.jsonl','bundle.json','records.jsonl'] if (f/name).exists()]
provenance={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
output=dict(runs=runs,summary=summary,source_sha256=provenance,scope='Two starts per mode; send-to-last-token, first frame omitted by original rule. Controller baseline and sequential profiler clients have different overload policies. This does not approve individual harness samplers or establish a population p99 bound.',any_reported_shared_frames=any(r['shared'] for r in runs))
(ROOT/'overhead-audit.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps(dict(summary=summary,any_reported_shared_frames=output['any_reported_shared_frames']),indent=2))
if __name__=='__main__':
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 keys=['unprofiled','nsys','nsys + SoC metrics','nsys + CUDA memory usage']
 fig,ax=plt.subplots(figsize=(10,4.7));colors=['#596b7a','#4775a8','#228776','#d48b35']
 for i,(key,color) in enumerate(zip(keys,colors)):
  values=groups[key];ax.scatter(values,[i]*len(values),color=color,s=70,zorder=3)
  ax.plot([min(values),max(values)],[i,i],color=color,linewidth=3)
  ax.annotate(f"{statistics.mean(values):.1f} ms",(max(values),i),xytext=(10,0),textcoords='offset points',va='center')
 ax.set_yticks(range(4),['Unprofiled controller','Nsight Systems','Nsight + SoC counters','Nsight + CUDA memory']);ax.invert_yaxis();ax.set_xlabel('Median send-to-last-token time per start (ms)');ax.set_xlim(min(min(v) for v in groups.values())-2,max(max(v) for v in groups.values())+3)
 ax.set_title('Existing profiler check: two starts per mode',loc='left',fontweight='bold');ax.grid(axis='x',alpha=.15);ax.spines[['top','right']].set_visible(False)
 fig.text(.02,.02,'Dots show individual starts; lines show their range, not a confidence interval.\nDifferent clients: this is not the individual harness-sampler validation.',fontsize=9)
 fig.tight_layout(rect=(0,.09,1,1));fig.savefig(ROOT/'profiler-overhead.png',dpi=180);plt.close(fig)
