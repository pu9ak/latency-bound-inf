"""One bounded recovery admission; never signal foreign processes or relax eligibility."""
import hashlib,json,os,subprocess,time
from pathlib import Path
from datetime import datetime,timedelta
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4');COORD=Path('/home/pulak/Desktop/GPU_COORDINATION.md');STATUS=ROOT/'recovery-20261221-status.json'
def save(status,**kw):STATUS.write_text(json.dumps(dict(status=status,updated=datetime.now().astimezone().isoformat(),**kw),indent=2)+'\n')
def main():
 with COORD.open('a') as f:f.write('\nCodex needs GPU '+datetime.now().astimezone().isoformat(timespec='seconds')+': integration acceptance is now captured and CPU audits are published. Preparing one bounded retry of the remaining30 requests per format for#7. No GPU reservation yet: wait up to20minutes for60seconds without compute holders or debugger. Any new coordination entry cancels admission for review. No foreign process is signalled; eligibility and statistical gates remain unchanged.\n')
 observed=hashlib.sha256(COORD.read_bytes()).hexdigest();deadline=time.monotonic()+1200;quiet=None;save('waiting-for60second-empty-compute-window')
 while time.monotonic()<deadline:
  if hashlib.sha256(COORD.read_bytes()).hexdigest()!=observed:save('blocked-new-coordination-entry');return
  try:r=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
  except subprocess.TimeoutExpired:save('blocked-device-query-timeout');return
  debugger=subprocess.run(['pgrep','-x','cuda-gdb'],capture_output=True).returncode==0
  if r.returncode:save('blocked-unreadable-device',stderr=r.stderr);return
  if r.stdout.strip() or debugger:quiet=None;save('waiting-for-foreign-work-to-finish',compute_holders=r.stdout,debugger=debugger)
  elif quiet is None:quiet=time.monotonic()
  elif time.monotonic()-quiet>=60:break
  time.sleep(5)
 else:save('blocked-no-uninterrupted-admission-window');return
 for filename,meta in json.loads((ROOT/'build-provenance.json').read_text())['binaries'].items():
  if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=meta['sha256']:save('blocked-native-binary-changed',filename=filename);return
 if hashlib.sha256(COORD.read_bytes()).hexdigest()!=observed:save('blocked-new-coordination-entry');return
 directory=ROOT/'initial-recovery-04';directory.mkdir(exist_ok=False);now=datetime.now().astimezone()
 with COORD.open('a') as f:f.write('\nCodex '+now.isoformat(timespec='seconds')+': reserves a bounded45minute GPU window for replacement blocks7-9, after60seconds with no compute holder or debugger. Seven original eligible blocks remain. All three interrupted recovery attempts stay excluded. Same native binaries and per-request worker; no interim test. Fixed clocks will be restored and verified by the detached collector and independent guardian. New coordination entries revoke collection.\n')
 plan=json.loads((ROOT/'protocol-template.json').read_text());plan.update(jobs=plan['jobs'][7:10],requests_per_arm=30,blocks=3,block_ids=[7,8,9],combined_initial_target_per_arm=100,require_guardian=True,expected_coordination_sha256=hashlib.sha256(COORD.read_bytes()).hexdigest(),lease_expires_at=(now+timedelta(minutes=45)).isoformat(),runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),screening_scope='Compute holders screened; resident graphics inactivity not established.',prior_attempts='Original block7 and recovery01-03 quarantined; no latency-based exclusions')
 (directory/'protocol.json').write_text(json.dumps(plan,indent=2)+'\n')
 result=subprocess.run([str(REPO/'.venv/bin/python'),str(ROOT/'launch_detached.py'),str(directory)],cwd=REPO,capture_output=True,text=True,timeout=20);(directory/'launch-output.txt').write_text(result.stdout+result.stderr)
 if result.returncode:save('blocked-collector-launch',error=result.stderr);return
 with (ROOT/'finalizer-04.log').open('x') as log:
  p=subprocess.Popen([str(REPO/'.venv/bin/python'),'-u',str(ROOT/'finalize_recovery_04.py')],cwd=REPO,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
 save('collecting-replacement-blocks',directory=str(directory),finalizer_pid=p.pid)
try:main()
except BaseException as exc:save('failed-partial-data-preserved',error=repr(exc));raise
