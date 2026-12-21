import hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timedelta
ROOT=Path(__file__).parent;P=ROOT/'pilot'
original=json.loads((P/'progress.json').read_text())
archive=P/'attempt-1';archive.mkdir(exist_ok=True)
assert not (archive/'progress.json').exists(),'Do not overwrite the original attempt'
shutil.copy2(P/'progress.json',archive/'progress.json')
shutil.copytree(P/'configs',archive/'configs')
for n in ['protocol.json','metadata.json','campaign.log']:
 shutil.copy2(P/n,archive/n)
quarantine=[x for x in original['completed'] if x['stack']=='A' and x['pair']>=5]
for x in quarantine:
 x['exclusion_reason']='Whole paired start overlaps or follows the 06:03 GPU ownership revocation; Frameglass capture/clock regime starts at 06:07. Pair5 excluded together; pair6 incomplete.'
eligible=[x for x in original['completed'] if x not in quarantine]
assert len(eligible)==30
state=dict(start=original['start'],status='prepared-resume',completed=eligible,quarantined=quarantine,
 original_attempt='attempt-1/progress.json',failed_warmup=original['active'],
 failure_note=original['error'],resume_start=datetime.now().astimezone().isoformat())
(P/'progress.json').write_text(json.dumps(state,indent=2)+'\n')
plan=json.loads((P/'protocol.json').read_text());plan['jobs']=[x for x in plan['jobs'] if x['stack']=='A' and x['pair']>=5]
plan.update(resume_reason='Finish the initial100 eligible requests per condition; no statistical effect was inspected. Do not count quarantined data as accepted samples.',
 expected_coordination_sha256=hashlib.sha256(Path('/home/pulak/Desktop/GPU_COORDINATION.md').read_bytes()).hexdigest(),
 lease_expires_at=(datetime.now().astimezone()+timedelta(minutes=75)).isoformat(),
 guard='Stop owned process group if coordination file changes or lease expires. Preserve partial data. Release GPU in finally.')
(P/'resume-protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
print('Preserved attempt1; eligible A50/condition and B100/condition; resume10cells only.')
