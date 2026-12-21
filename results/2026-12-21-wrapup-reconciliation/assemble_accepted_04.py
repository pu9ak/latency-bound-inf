"""Build an explicit accepted index; never replace or relabel original attempts."""
import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def reference_bounds(directory):
 bounds={}
 for name in ['gpu','processes','host-cpu']:
  path=directory/f'reference-{name}.jsonl';first=last=None
  with path.open() as stream:
   for line in stream:
    row=json.loads(line);timestamp=row['t_ns']
    if first is None:first=timestamp
    assert last is None or timestamp>=last
    last=timestamp
  assert first is not None
  bounds[name]=(first,last)
 return bounds

def main():
 old,new=ROOT/'initial-resumed',ROOT/'initial-recovery-04'
 state=json.loads((new/'progress.json').read_text())
 assert state['status']=='collection-complete' and state['clock_restore']['verified']
 assert len(state['completed'])==3
 original=json.loads((old/'progress.json').read_text())
 audit=json.loads((old/'interruption-audit.json').read_text())
 assert audit['eligible_blocks']==list(range(7)) and audit['quarantined_blocks']==[7]
 entries=original['completed'][:7]+state['completed']
 assert len(entries)==10
 target=ROOT/'initial-accepted-20261221';target.mkdir(exist_ok=False)
 plan=json.loads((ROOT/'protocol-template.json').read_text())
 accepted=[];coverage=[]
 bounds={old:reference_bounds(old),new:reference_bounds(new)}
 for block,entry in enumerate(entries):
  origin=old if block<7 else new
  path=origin/'runs'/Path(entry['records']).name
  data=json.loads(path.read_text());assert data['complete'] and entry['returncode']==0
  assert data['job']['block']==block
  assert data['job']['input_indices']==plan['jobs'][block]['input_indices']
  assert data['job']['arms']==plan['jobs'][block]['arms']
  calls=[r for arm in data['arms'] for r in arm['records']]
  assert len(calls)==30 and all(r['error'] is None for r in calls)
  first=min(r['sent_ns'] for r in calls);last=max(r['end_ns'] for r in calls)
  assert all(a<=first<=last<=b for a,b in bounds[origin].values()), 'Missing reference bracketing'
  coverage.append(dict(block=block,era=origin.name,reference_bounds=bounds[origin],first_sent_ns=first,last_end_ns=last,sha256=sha(path)))
  accepted.append(dict(entry,record_relative_path=os.path.relpath(path,target)))
 (target/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
 (target/'progress.json').write_text(json.dumps(dict(status='collection-complete',completed=accepted,clock_restore=state['clock_restore'],original_attempt_clock_restoration='Original collector did not finalize; Frameglass reported restoring defaults before recovery. Original clock files retained.',combination='Seven eligible original blocks plus three replacement blocks. Original block7 remains quarantined. No interim significance test.'),indent=2)+'\n')
 (target/'coverage-audit.json').write_text(json.dumps(coverage,indent=2)+'\n')
 print(target)
if __name__=='__main__':main()
