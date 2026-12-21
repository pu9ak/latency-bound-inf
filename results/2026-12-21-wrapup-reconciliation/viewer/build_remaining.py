import hashlib,json,sqlite3,subprocess
from pathlib import Path
ROOT=Path(__file__).parent;CAM=Path('/home/pulak/Desktop/thor-four-experiments-campaign');FG=Path('/home/pulak/Desktop/latency-bound-inf-frameglass')
for attempt,stack in [('078-04','B')]:
 source=CAM/'attempts'/attempt;m=json.loads((source/'manifest.json').read_text());audit=json.loads((source/'trace-audit.json').read_text());assert m['complete'] and audit['valid'] and audit['run_id']==m['run_id']
 out=ROOT/'profiles'/m['run_id'];out.mkdir(parents=True,exist_ok=False)
 records=[json.loads(x) for x in (source/'tenant-0/records.jsonl').read_text().splitlines()];pid=m['tenants'][0]['pid'][0]
 db=sqlite3.connect('file:'+str(source/'profile.sqlite')+'?mode=ro',uri=True);target=sqlite3.connect(out/'profile.sqlite');target.execute('attach database ? as original',(str(source/'profile.sqlite'),))
 omitted=[]
 for (table,) in db.execute("select name from sqlite_master where type='table'"):
  if table in ('SOC_METRICS','GPU_METRICS','GENERIC_EVENTS','OSRT_CALLCHAINS','OSRT_FILE_ACCESS_EVENTS'):omitted.append(table);continue
  columns=[r[1] for r in db.execute(f'pragma table_info("{table}")')]
  where=f' where ((globalPid >>24) &16777215)={pid}' if table.startswith('CUPTI_ACTIVITY_KIND_') and 'globalPid' in columns else ''
  target.execute(f'create table "{table}" as select * from original."{table}"'+where)
 target.commit();target.close();db.close()
 frames=[dict(i=r['req_id'],t_send_monotonic_s=r['t_send'],t_done_monotonic_s=r['t_usable'],latency_ms=(r['t_usable']-r['t_scheduled'])*1000,prompt_ms=r['engine_prompt_ms'],text=r['output_text']) for r in records if r['t_send'] is not None]
 (out/'frames.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in frames));(out/'records.jsonl').write_text((source/'tenant-0/records.jsonl').read_text())
 meta=dict(preflight=json.loads((source/'preflight.json').read_text()),name='Controller '+stack+' '+attempt,run_id=m['run_id'],controller_run_id=m['run_id'],stack=stack,serving=dict(engine='llama' if stack=='A' else 'lerobot'),tenants=1,sharing='timeslice',deadline_s=20 if stack=='A' else None,deadline_origin='scheduled release',valid_for_timing=False,evidence_scope='background-observational; offline viewer adaptation',record_schema_version=None,source_schema='Original campaign did not declare a record schema version. No version has been invented.',trace_scope=dict(source=str(source),engine_pid=pid,omitted_display_tables=omitted,counters='Large device counter series omitted from display copy. Original trace remains unchanged.',cpu_gpu_clock_map='Original trace-audit.json accepted; no post-hoc remapping'),notes='All controller outcomes preserved. Displayed latency is release through usable result. B individual refill deadlines remain in records.jsonl. No isolated-performance claim.')
 (out/'meta.json').write_text(json.dumps(meta,indent=2)+'\n');(out/'source-trace-audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 subprocess.run([str(FG/'.venv/bin/python'),'-m','visualizer.bundle',str(out)],cwd=FG,check=True,stdout=(out/'build.log').open('w'),stderr=subprocess.STDOUT)
 b=json.loads((out/'bundle.json').read_text());assert b['meta']['run_id']==m['run_id'] and len(b['frames'])==len(frames)
 print(attempt,m['run_id'],len(frames),b['frame_match'],flush=True)
