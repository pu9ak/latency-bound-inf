"""Shared-host functional cleanup check; never a performance measurement."""
import hashlib,json,os,signal,subprocess,sys,time
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).parent
REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4')
sys.path.insert(0,str(REPO)); sys.path.insert(0,'/home/pulak/Desktop/issue7-stage-timing-20261219')
from common import settings
from lease_guard import descendants,signal_same
COORD=Path('/home/pulak/Desktop/GPU_COORDINATION.md')
if len(sys.argv)>1 and sys.argv[1]=='worker':
 from harness import config,controller,serving
 cfg=config.load(Path(sys.argv[2])); controller.run_cell(cfg,cfg.cells[0],serving.select(cfg),None,None,functional=True)
 raise SystemExit
if subprocess.run(['pgrep','-x','cuda-gdb'],capture_output=True).returncode==0:
 raise SystemExit('Debugger active; do not overlap')
root=ROOT/('controller-interrupt-functional-'+datetime.now().strftime('%Y%m%d-%H%M%S'));root.mkdir()
config=(Path('/home/pulak/Desktop/issue3-controller-capture-20261220/a-functional.toml').read_text()
 .replace('issue3-controller-capture-20261220/cells',str(root.relative_to(Path('/home/pulak/Desktop'))/'cells'))
 .replace('port = 18431','port = 18432').replace('frames = 3','frames = 100')
 .replace('cadence_s = 0.2','cadence_s = 1').replace('monitors = ["device", "gpu_util"]','monitors = []'))
config+='\nco_runner = "compute"\nco_runner_bin = "/home/pulak/Desktop/issue12-corunner-20261219/gpu-co-runner"\nco_runner_size = 512\nco_runner_memory_mib = 16\nco_runner_pause_ms = 10\n'
(root/'config.toml').write_text(config)
initial=settings()
with COORD.open('a') as f:f.write('\nCodex functional overlap '+datetime.now().astimezone().isoformat(timespec='seconds')+': one bounded actual-controller interruption check, plain CUDA only, port18432, small compute co-runner, no clock changes, no profiler. Shared timings are ineligible for performance. Only owned processes receive cleanup signals. Maximum duration150seconds.\n')
coord=hashlib.sha256(COORD.read_bytes()).hexdigest()
report=dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),scope='functional cleanup only',performance_eligible=False,runtime_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip(),initial_settings=initial,foreign_processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],text=True))
owned={};process=None
try:
 with (root/'controller.log').open('w') as log:
  process=subprocess.Popen([str(REPO/'.venv/bin/python'),str(Path(__file__).resolve()),'worker',str(root/'config.toml')],cwd=REPO,env=dict(os.environ,PYTHONPATH=str(REPO)),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
  report['controller_pid']=process.pid
  deadline=time.monotonic()+100
  while process.poll() is None:
   owned.update(descendants(process.pid))
   if hashlib.sha256(COORD.read_bytes()).hexdigest()!=coord:raise RuntimeError('Coordination changed')
   logs=list((root/'cells').glob('*/llama-server.log'))
   if logs and 'stop processing: n_tokens' in logs[0].read_text():break
   if time.monotonic()>deadline:raise TimeoutError('No completed warmup/request within100s')
   time.sleep(.1)
  if process.poll() is not None:raise RuntimeError('Controller exited before interruption')
  report['interruption_after_native_task_completion']=True
  report['signal']='SIGINT';report['signal_ns']=time.monotonic_ns();process.send_signal(signal.SIGINT)
  report['returncode']=process.wait(timeout=30)
finally:
 if process is not None:
  owned.update(descendants(process.pid))
  if process.poll() is None:
   signal_same(process.pid,owned.get(process.pid),signal.SIGINT)
   try:process.wait(timeout=10)
   except subprocess.TimeoutExpired:pass
  for pid,start in owned.items():
   if Path(f'/proc/{pid}').exists():signal_same(pid,start,signal.SIGKILL)
  if process.poll() is None:process.wait(timeout=5)
 report['owned_processes']=owned
 report['surviving_owned']= {pid:start for pid,start in owned.items() if descendants(pid).get(pid)==start}
 report['final_settings']=settings();report['clock_policy_unchanged']=report['final_settings']==initial
 manifests=list((root/'cells').glob('*/manifest.json'))
 if manifests:
  manifest=json.loads(manifests[0].read_text());report.update(manifest=str(manifests[0]),complete=manifest['complete'],aborted=manifest.get('aborted'),resource_co_runner=manifest.get('resource_co_runner'))
 (root/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 with COORD.open('a') as f:f.write('\nCodex functional overlap done '+datetime.now().astimezone().isoformat(timespec='seconds')+': actual-controller interruption check ended. Clock policy unchanged='+str(report['clock_policy_unchanged'])+'. Surviving owned PIDs='+str(report['surviving_owned'])+'. No performance claim. Original Frameglass reservation/handoff rules remain in force.\n')
 print(root)
