"""Reconcile observed frames without relabelling unexplained elapsed time as CPU."""
import csv,json,sqlite3,hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).parent;PROFILES=Path('/home/pulak/Desktop/wrapup-viewer-20261221/profiles')
def union(spans):
 total=0;end=None
 for a,b in sorted(spans):
  if b<=a:continue
  total+=b-max(a,end) if end is not None and a<end<b else b-a if end is None or a>=end else 0
  end=max(end or b,b)
 return total
rows=[];sources=[]
for ident,stack in [('a08b9bde-50b8-4118-8df8-45c606bafe66','A'),('b63040b1-6aef-41be-8e03-64f10f29cbf8','B')]:
 p=PROFILES/ident;meta=json.loads((p/'meta.json').read_text());audit=json.loads((p/'source-trace-audit.json').read_text());assert audit['valid'] and audit['run_id']==ident
 records=[json.loads(x) for x in (p/'records.jsonl').read_text().splitlines()];pid=meta['trace_scope']['engine_pid'];db=sqlite3.connect('file:'+str(p/'profile.sqlite')+'?mode=ro',uri=True);base=db.execute('select systemClockNs from TARGET_INFO_SESSION_START_TIME').fetchone()[0]
 tables={x[0] for x in db.execute("select name from sqlite_master where type='table'")};events={}
 for table in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
  events[table]=db.execute(f'select start,end from {table} where ((globalPid >>24)&16777215)=?',(pid,)).fetchall() if table in tables else []
 candidates=[r for r in records if r['t_send'] is not None and (stack=='A' or r['deadline'] is not None)];ordered=sorted(candidates,key=lambda r:r['t_engine_ready']-r['t_engine_submit']);picks=[('median observed',ordered[(len(ordered)-1)//2]),('slowest observed',ordered[-1])]
 for label,r in picks:
  a=int(r['t_send']*1e9)-base;b=int(r['t_usable']*1e9)-base
  clipped={name:[(max(a,x),min(b,y)) for x,y in values if x<b and y>a] for name,values in events.items()};kernels=clipped['CUPTI_ACTIVITY_KIND_KERNEL'];copies=clipped['CUPTI_ACTIVITY_KIND_MEMCPY']+clipped['CUPTI_ACTIVITY_KIND_MEMSET'];joint=union(kernels+copies)/1e6
  original=next(x for x in audit['requests'] if x['tenant']==0 and x['req_id']==r['req_id']);assert len(kernels)==original['kernel_count']
  calls_path=Path(meta['trace_scope']['source'])/('native_calls.json' if stack=='A' else 'policy_calls.json');calls=json.loads(calls_path.read_text())
  native_cpu=policy_thread_cpu=None
  if stack=='A':
   matches=[x for x in calls if abs(x['boundary']['submit_ns']/1e9-r['t_engine_submit'])<1e-6];assert len(matches)==1;native_cpu=matches[0]['boundary']['process_cpu_ns']/1e6
  else:
   matches=[x for x in calls if r['t_engine_submit']<=x['start']<=x['end']<=r['t_engine_ready']];assert len(matches)==1;policy_thread_cpu=matches[0]['thread_cpu_ns']/1e6
  parts=dict(wait_to_send_ms=(r['t_send']-r['t_scheduled'])*1000,send_to_engine_ms=(r['t_engine_submit']-r['t_send'])*1000,engine_ms=(r['t_engine_ready']-r['t_engine_submit'])*1000,ready_to_usable_ms=(r['t_usable']-r['t_engine_ready'])*1000)
  elapsed=(r['t_usable']-r['t_scheduled'])*1000;assert abs(sum(parts.values())-elapsed)<1e-6
  rows.append(dict(stack=stack,run_id=ident,request_id=r['req_id'],selection=label,scheduled_to_usable_ms=elapsed,**parts,kernel_union_ms=union(kernels)/1e6,copy_union_ms=union(copies)/1e6,gpu_recorded_union_ms=joint,send_to_usable_not_covered_by_recorded_gpu_ms=(r['t_usable']-r['t_send'])*1000-joint,kernel_count=len(kernels),background_context_overlap_ms=original.get('background_context_overlap_ms'),native_engine_process_cpu_ms=native_cpu,policy_thread_cpu_ms=policy_thread_cpu,scope='Background-observational profiling. Event spans are not hardware SM-active time. The uncovered interval is not a CPU attribution.'))
 sources.append(dict(run_id=ident,source_trace=meta['trace_scope']['source'],display_sqlite=str(p/'profile.sqlite'),records_sha256=hashlib.sha256((p/'records.jsonl').read_bytes()).hexdigest()));db.close()
fresh=PROFILES/'1572b566-60ba-4b1e-a782-1e4cc7790404';overwrite=json.loads((fresh/'identity-and-time-audit.json').read_text());assert overwrite['marker_ids']==[0,2] and overwrite['overwritten_ids']==[1] and not overwrite['problems']
(ROOT/'audit.json').write_text(json.dumps(dict(rows=rows,sources=sources,overwrite=overwrite,selection_rule='Median and maximum engine interval within each saved capture. B priming excluded. These are observed representatives, not population median or p99 estimates.'),indent=2)+'\n')
with (ROOT/'frames.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,axes=plt.subplots(1,2,figsize=(12,5))
for ax,stack in zip(axes,['A','B']):
 selected=[r for r in rows if r['stack']==stack];left=[0.,0.]
 for field,label,color in [('wait_to_send_ms','Release to send','#aab3bd'),('send_to_engine_ms','Before engine','#d48b35'),('engine_ms','Engine interval','#4775a8'),('ready_to_usable_ms','Result handling','#228776')]:
  values=[r[field] for r in selected];ax.barh([0,1],values,left=left,label=label,color=color);left=[a+b for a,b in zip(left,values)]
 ax.set_yticks([0,1],[f"{r['selection']}\nrequest {r['request_id']}" for r in selected]);ax.invert_yaxis();ax.set_xlabel('Scheduled release to usable result (ms)');ax.set_title('Satellite' if stack=='A' else 'Robot refills');ax.spines[['top','right']].set_visible(False)
 for i,r in enumerate(selected):ax.text(left[i]+max(left)*.02,i,f"{left[i]:.1f} ms",va='center',fontsize=9)
 ax.set_xlim(0,max(left)*1.24)
axes[1].legend(loc='upper center',bbox_to_anchor=(.3,-.2),ncol=2,frameon=False,fontsize=9)
fig.suptitle('Frame timing in accepted traces · background activity retained',fontweight='bold');fig.text(.02,.02,'The engine interval includes CPU work, GPU work and waits. Recorded GPU event unions are listed separately;\nthey overlap this partition and must not be stacked or added to it.',fontsize=9);fig.tight_layout(rect=(0,.15,1,.93));fig.savefig(ROOT/'frame-timing.png',dpi=180);plt.close(fig)
print(json.dumps(rows,indent=2))
