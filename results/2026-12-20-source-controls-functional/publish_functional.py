"""Preserve functional evidence after the timing collector releases the host."""
import hashlib,json,shutil,subprocess,time,traceback
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4');PYTHON=str(REPO/'.venv/bin/python')
WAIT=Path('/home/pulak/Desktop/issue7-stage-timing-20261219/initial-recovery-02/recovery-state.json')
STATUS=ROOT/'publisher-status.json';FUNCTIONAL=ROOT/'functional-20261220-041954'
def save(status,**kw):STATUS.write_text(json.dumps(dict(status=status,updated=datetime.now().astimezone().isoformat(),**kw),indent=2)+'\n')
def run(argv):return subprocess.check_output(argv,cwd=REPO,text=True)
def main():
 save('waiting-for-timing-collection-release')
 until=time.monotonic()+70*60
 while time.monotonic()<until:
  if WAIT.exists() and json.loads(WAIT.read_text()).get('finished'):break
  time.sleep(15)
 else:save('blocked-wait-deadline');return
 # Serialize repository writes with the native comparison publisher.
 finalizer=Path('/home/pulak/Desktop/issue7-stage-timing-20261219/finalizer-status.json')
 until=time.monotonic()+10*60
 while time.monotonic()<until:
  if finalizer.exists() and json.loads(finalizer.read_text())['status'] in ('initial-result-published','failed-results-preserved','blocked-collection-incomplete','blocked-wait-deadline'):break
  time.sleep(5)
 else:save('blocked-other-publisher');return
 save('auditing-functional-records')
 run([PYTHON,str(ROOT/'audit_functional.py'),str(FUNCTIONAL)])
 audit=json.loads((FUNCTIONAL/'functional-audit.json').read_text());assert audit['passed'] and len(audit['cells'])==24
 destination=REPO/'results/2026-12-20-source-controls-functional';destination.mkdir(exist_ok=False)
 for name in ['run_block.py','run_block-scope-attempt.py','run_campaign.py','run_campaign-pre-guardian.py','guardian.py','launch_detached.py','check_guardian.py','guardian-tests.json','common.py','lease_guard.py','prepare.py','protocol-template.json','analyse.py','functional_checks.py','audit_functional.py','publish_functional.py']:
  shutil.copyfile(ROOT/name,destination/name)
 for name in ['functional-20261220-041917','functional-20261220-041954']:
  shutil.copytree(ROOT/name,destination/name)
 text='''# Source-control worker qualification\n\nAll24 functional cells complete: two stacks × no load/small compute load × six source settings. Each cell has a unique run UUID, schema version1, complete terminal records and passing controller functional checks. None is performance eligible.\n\nStack A schedules one measured image per cell. Stack B dispatches150 ticks per cell,30Hz, with50×6 action chunks and refill threshold25. The real SO100 observations and pinned SmolVLA checkpoint are used. Each source/load block shares a resident model and prepared replay inputs; the policy RNG and state reset between source arms.\n\nThe six settings are off, device10ms, device10ms plus memory-clock100ms, tegrastats100ms, GPU utilization100ms, and process polling1s. The small functional co-runner uses matrix512, memory16MiB and pause10ms. This does not characterize the full default load.\n\nThe audit verifies complete outcomes, unique identity, action shape, readable CPU counters, co-runner cleanup, and final device-sample coverage after the measurement endpoint. Raw records preserve all warmups and calls, action arrays, helper CPU readings and whole-query child CPU. CPU clocks are read sequentially. The maximum observed thread-minus-process excess is2,547ns; it is retained, not clamped. This is a read-window difference, not a calibrated error bound. Do not add process and worker CPU because their scopes overlap.\n\nAn earlier attempt failed before measuring cells because it selected both functional and observed-contention modes. The worker now selects one scope. Its failed records remain archived. No clock policy changed.\n\nThe frozen performance protocol is separate:100 scheduled A frames per source/load condition across ten starts;2750 B ticks per condition, with the actual refill count reported. Twenty prespecified process-CPU p99 contrasts use exact paired-block tests and Holm correction. Only corrected significance permits a separate independent confirmation. Shared functional timings cannot establish source overhead, acceptable rates, deadline impact, population p99 precision, or an isolated baseline.\n\nThe driver now has detached ownership recovery and an independent guardian. Three CPU-only subprocess checks pass. Production sampler choices in DESIGN.md remain provisional until the source-off/on campaign and profiling checks succeed.\n\nReproduce the functional record audit from this result directory on Thor:\n\n```bash\n../../.venv/bin/python audit_functional.py /home/pulak/Desktop/issue8-source-controls-20261220/functional-20261220-041954\n```\n\nThe saved protocol and worker retain original Thor paths for provenance. GPU reruns require a fresh coordination window. Do not run the performance campaign merely by copying these functional settings.\n'''
 (destination/'README.md').write_text(text)
 # Preserve raw files even where the repository ignores directories named runs.
 dirty=run(['git','status','--porcelain','--untracked-files=no']).strip()
 if dirty:raise RuntimeError('Tracked edits appeared; stop before committing: '+dirty)
 relative=str(destination.relative_to(REPO));run(['git','add','-f',relative])
 extra='results/2026-12-19-resource-loads/cleanup-postcheck.json'
 if (REPO/extra).exists():run(['git','add',extra])
 run(['git','commit','-m','Record24 functional source-control cells across both workloads'])
 revision=run(['git','rev-parse','HEAD']).strip();run(['git','push','origin','codex/phase4-validation']);run(['git','push','origin','HEAD:deadline-harness'])
 base=f'https://github.com/pu9ak/latency-bound-inf/blob/{revision}/'
 link=base+relative+'/'
 body=ROOT/'functional-result-comment.md'
 body.write_text('**Decision: Keep open for review.** All **24 functional cells** complete: two workloads × two load settings × six monitor settings. These results qualify the collection worker; they do not establish timing overhead.\n\n| Required outcome | Observed result | Evidence | Remaining work |\n| --- | --- | --- | --- |\n| Source-off/on performance results | All24 source/load/workload cells pass functional checks. Every cell has a unique UUID and complete records. | [Functional audit]('+link+'functional-20261220-041954/functional-audit.json) | Run the ten-start matched timing campaign; report feeder delay, frame time, misses and repeat variation. |\n| Reproduce and investigate unusual records | Action shapes, CPU counters, helper records, cleanup and device-sample endpoint coverage are checked. An earlier scope-selection failure is retained. Sequential CPU-clock reads show at most2.547microseconds thread-minus-process excess in these records; no values are clamped. | [Raw records and commands]('+link+'README.md) | Preserve clock-read scope limits in the timing analysis; investigate any performance anomaly. |\n| Approve timed-run sources and rates | The six candidate settings and fixed rates are frozen in the protocol. No new source approval is inferred from functional success. | [Protocol]('+link+'protocol-template.json) | Measure observer effects; update DESIGN.md from accepted evidence; keep replay captures separate. |\n\nA uses one scheduled image per cell. B uses150 scheduled30Hz ticks per cell,50-action chunks and a25-action refill threshold. The small compute-load check changes no clocks. **All functional timings are excluded from performance evidence.** The independent ownership guardian passes three CPU-only recovery checks.\n\n**Evidence revision:** ['+revision[:7]+'](https://github.com/pu9ak/latency-bound-inf/commit/'+revision+'). [Reproduction and limitations]('+link+'README.md). No issue is closed.\n')
 url8=run(['gh','issue','comment','8','--repo','pu9ak/latency-bound-inf','--body-file',str(body)]).strip()
 co=base+'results/2026-12-19-resource-loads/'
 body12=ROOT/'co-interruption-comment.md'
 body12.write_text('**Decision: Keep open for review.** Real controller interruption now passes for both CUDA co-runners.\n\n| Required outcome | Observed result | Evidence | Remaining work |\n| --- | --- | --- | --- |\n| Verify resource use without a tenant | No new resource-dominance claim is made. | [Prespecified characterization plan]('+co+'characterization-plan.json) | Collect independent compute/memory counters and bare iteration measurements. |\n| Interrupt and verify cleanup and iteration logs | Compute:551 buffered batches. Memory:534 batches. Both exit0 after controller SIGINT, with no surviving owned PIDs and unchanged clock policy. Incomplete manifests correctly record KeyboardInterrupt. | [Compute report]('+co+'controller-interrupt-functional-20261220-041743/report.json), [memory report]('+co+'controller-interrupt-functional-20261220-041813/report.json), [GPU PID post-check]('+co+'cleanup-postcheck.json) | None for these interruption cases. |\n| Save S6 comparison and repeat variation | Functional readiness, identity, logs and cleanup are verified. No S6 miss-rate result is claimed. | [Settings, raw logs and commands]('+co+'README.md) | Run matched no-load, compute-load and memory-load S6 conditions across independent starts. |\n\nThese checks use the actual Stack A controller and native model task completion. Both contexts report20SMs. Functional settings are matrix512, memory16MiB, batch1 and pause10ms; all timings are ineligible for performance. An earlier HTTP-log-trigger failure is preserved separately. No foreign process was stopped.\n\n**Evidence:** ['+revision[:7]+'](https://github.com/pu9ak/latency-bound-inf/commit/'+revision+'). [Reproduction]('+co+'README.md). No issue is closed.\n')
 url12=run(['gh','issue','comment','12','--repo','pu9ak/latency-bound-inf','--body-file',str(body12)]).strip()
 save('functional-milestones-published',revision=revision,issue8=url8,issue12=url12)
try:main()
except BaseException as exc:
 save('failed-evidence-preserved',error=repr(exc),traceback=traceback.format_exc());raise
