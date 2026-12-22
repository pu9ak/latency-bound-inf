"""After guarded collection finishes, publish the complete initial comparison only."""
import gzip,hashlib,json,os,shutil,subprocess,time,traceback
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4');PYTHON=str(REPO/'.venv/bin/python')
STATUS=ROOT/'finalizer-status-05.json'

def save(status,**extra):STATUS.write_text(json.dumps(dict(status=status,updated=datetime.now().astimezone().isoformat(),**extra),indent=2)+'\n')
def run(argv,**kw):return subprocess.check_output(argv,cwd=REPO,text=True,**kw)
def sha(path):
 with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
 save('waiting-for-complete-recovery')
 until=time.monotonic()+70*60
 while time.monotonic()<until:
  path=ROOT/'initial-recovery-05'/'recovery-state.json'
  if path.exists():
   state=json.loads(path.read_text())
   if state.get('finished'):
    progress=json.loads((path.parent/'progress.json').read_text())
    if progress['status']!='collection-complete' or not state.get('clock_restore_verified'):
     save('blocked-collection-incomplete',progress=progress);return
    break
  time.sleep(15)
 else:save('blocked-wait-deadline');return
 # Leave the collector and guardian enough time to finish their own release records.
 time.sleep(5)
 with Path('/home/pulak/Desktop/GPU_COORDINATION.md').open('a') as f:
  f.write('\nCodex CPU analysis '+datetime.now().astimezone().isoformat(timespec='seconds')+': the guarded initial format collection finished and restored clocks. No new GPU work starts. CPU analysis, plotting and raw-data compression now run for approximately2minutes; do not use this interval as an idle-CPU baseline. A significant corrected primary result only permits an independent confirmation; none starts without a new coordinated window.\n')
 save('validating-and-analysing')
 run([PYTHON,str(ROOT/'assemble_accepted_05.py')])
 run([PYTHON,str(ROOT/'analyse.py'),str(ROOT/'initial-accepted-20261221')])
 run([PYTHON,str(ROOT/'render.py'),str(ROOT/'initial-accepted-20261221')])
 analysis=json.loads((ROOT/'initial-accepted-20261221'/'analysis.json').read_text())
 recovery_revision=json.loads((ROOT/'initial-recovery-05'/'protocol.json').read_text())['runtime_commit']
 assert len(analysis['request_rows'])==300
 answers={}
 for r in analysis['request_rows']:
  key=(r['block'],r['input_index']);answers.setdefault(key,set()).add((r['text'],r['prompt_tokens']))
 assert len(answers)==100 and all(len(v)==1 for v in answers.values())
 assert all(v['scheduled']==100 and v['answers']==100 for v in analysis['conditions'].values())
 from PIL import Image
 for p in (ROOT/'initial-accepted-20261221'/'figures').glob('*.png'):
  with Image.open(p) as image:assert image.width>=1000 and image.height>=500;image.verify()
 destination=REPO/'results'/'2026-12-21-frontend-controls-complete';destination.mkdir(exist_ok=False)
 index=[]
 for folder in ['initial-resumed','initial-recovery','initial-recovery-02','initial-recovery-03','initial-recovery-04','initial-recovery-05','initial-accepted-20261221','vision-accounting']:
  for p in sorted((ROOT/folder).rglob('*')):
   if not p.is_file() or '__pycache__' in p.parts:continue
   rel=p.relative_to(ROOT);out=destination/rel
   compressed=p.stat().st_size>10_000_000
   if compressed:out=out.with_suffix(out.suffix+'.gz')
   out.parent.mkdir(exist_ok=True,parents=True)
   if compressed:
    with p.open('rb') as inp,out.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0) as gz:shutil.copyfileobj(inp,gz)
   else:shutil.copyfile(p,out)
   index.append(dict(source=str(p),archive=str(out.relative_to(destination)),source_sha256=sha(p),archive_sha256=sha(out),gzip=compressed))
 for name in ['run_block.py','run_campaign.py','run_campaign-first-version.py','guardian.py','launch_detached.py','common.py','lease_guard.py','assemble_accepted_05.py','analyse.py','render.py','protocol-template.json','build-provenance.json','measurement-source-audit.json','native-stage-hook.patch','native-component-tests.txt','native-pixel-equality.json','png-structure.json','gpu-screening-scope.json','finalize_recovery_05.py']:
  shutil.copyfile(ROOT/name,destination/name)
 (destination/'archive-index.json').write_text(json.dumps(index,indent=2)+'\n')
 for item in index:
  if item['gzip']:
   with gzip.open(destination/item['archive'],'rb') as stream:assert hashlib.file_digest(stream,'sha256').hexdigest()==item['source_sha256']
 arms=['compressed-base64','uncompressed-base64','uncompressed-binary'];names=['Original PNG + base64','Uncompressed PNG + base64','Uncompressed PNG + binary']
 cpu='| Format | Process | Median CPU (ms) | Observed p99 CPU (ms) |\n| --- | --- | ---: | ---: |\n'
 for arm,name in zip(arms,names):
  for key,label in [('client_process_cpu_ms','Python client'),('server_process_cpu_ms','Native server')]:
   metric=analysis['conditions'][arm]['metrics'][key];cpu+=f"| {name} | {label} | {metric['p50_ms']:.3f} | {metric['p99_ms']:.3f} |\n"
 stage='| Native thread CPU stage | Original PNG + base64 p99 (ms) | Uncompressed + base64 p99 (ms) | Uncompressed + binary p99 (ms) |\n| --- | ---: | ---: | ---: |\n'
 for key,label in [('png_decode_thread_cpu_ms','PNG decoding'),('request_parsing_thread_cpu_ms','Request parsing'),('chat_and_media_thread_cpu_ms','Chat and media handling')]:
  values=[analysis['conditions'][a]['metrics'][key]['p99_ms'] for a in arms];stage+='| '+label+' | '+' | '.join(f'{x:.3f}' for x in values)+' |\n'
 tests='| Prespecified server CPU p99 contrast | Difference (ms) | Holm p | Independent confirmation permitted |\n| --- | ---: | ---: | --- |\n'
 for label,result in analysis['contrasts'].items():tests+=f"| {label} | {result['effect_ms']:.3f} | {result['holm_adjusted_p']:.6f} | {'Yes' if result['permits_confirmation'] else 'No'} |\n"
 metrics=analysis['conditions'];decode_delta=metrics[arms[1]]['metrics']['png_decode_thread_cpu_ms']['p99_ms']-metrics[arms[0]]['metrics']['png_decode_thread_cpu_ms']['p99_ms']
 explanation=f'The uncompressed-base64 PNG decoder thread p99 changes by {decode_delta:+.3f} ms relative to compressed-base64. The 83-tile checks establish identical decoded pixels and identical inflated scanline streams. The storage change replaces compressed DEFLATE blocks with stored blocks while retaining zlib framing and PNG row reconstruction. Whole-process CPU also includes inference submission and other native work; its p99 change must be read from its own measurement. The binary envelope changes JSON/base64 handling, rather than PNG pixels. These controls support stage attribution; they do not isolate every transport or scheduling effect.'
 limitations='These are observed sample percentiles from100 requests per format, not a population p99 bound or an equivalence result. CPU percentiles must not be added. Elapsed partition closure is arithmetic and does not resolve upload/framework or response/client mechanisms independently. GPU kernel active time is not measured here. Reported native prompt_ms includes vision encoding, as established by the source audit. Original blocks0–6 and recovery blocks7–9 form two collection eras with the same request worker and native binary bytes; the recovery driver adds a constant ownership guardian. All original attempts remain preserved, including the entire quarantined block7. Compute activity was screened; resident Xorg/GNOME graphics inactivity was not established. Do not describe this as proof of complete GPU exclusivity. The20-second experimental deadline starts at the diagnostic scheduled release; input preparation precedes that release. This does not establish the proposed decoded-input application deadline.'
 misses=', '.join(f"{name}: {metrics[arm]['misses']}/100" for arm,name in zip(arms,names))
 report='# Completed initial frontend comparison\n\n'+cpu+'\n'+stage+'\n'+tests+'\n'+explanation+'\n\n'+limitations+'\n\nDeadline misses: '+misses+'.\n\n![CPU by process](initial-accepted-20261221/figures/cpu-by-process.png)\n\n![Elapsed stages](initial-accepted-20261221/figures/outside-engine-stages.png)\n\n![Decoder and process distributions](initial-accepted-20261221/figures/decoder-and-process-tails.png)\n\nRaw records, independent-start summaries, elapsed stages, protocol, source hashes and reference coverage are preserved. Large reference streams use deterministic gzip; decompress them before JSONL analysis. Model weights and compiled binaries remain on Thor and are identified by hashes.\n\nReproduce from this directory in the repository environment:\n\n```bash\n../../.venv/bin/python analyse.py initial-accepted-20261221\n../../.venv/bin/python render.py initial-accepted-20261221\n```\n\nThe accepted index points to raw blocks by relative path. No interim p-value was used. A permitted independent100-request confirmation is a separate campaign and has not run. The same-token-count text control, fully independent transport/response attribution, and any required confirmation remain outstanding.\n'
 (destination/'README.md').write_text(report)
 save('publishing-validated-initial-result')
 # Never include unrelated tracked edits in an unattended evidence commit.
 dirty=run(['git','status','--porcelain','--untracked-files=no']).strip()
 if dirty:raise RuntimeError('Tracked edits appeared; preserve results and stop before committing: '+dirty)
 relative=str(destination.relative_to(REPO))
 run(['git','add','-f',relative]);run(['git','commit','-m','Record complete100-per-format frontend CPU comparison'])
 revision=run(['git','rev-parse','HEAD']).strip()
 run(['git','push','origin','codex/phase4-validation'])
 run(['git','push','origin','HEAD:deadline-harness'])
 link=f'https://github.com/pu9ak/latency-bound-inf/blob/{revision}/{relative}/'
 raw=f'https://raw.githubusercontent.com/pu9ak/latency-bound-inf/{revision}/{relative}/initial-accepted-20261221/figures/'
 comment='**Decision: Keep open for review.** The initial **100 requests per format** are complete. The primary metric is process CPU time.\n\n![CPU time by process]('+raw+'cpu-by-process.png)\n\n'+cpu+'\n'+stage+'\n'+tests+'\n'+explanation+'\n\n![Outside-engine elapsed stages]('+raw+'outside-engine-stages.png)\n\n![CPU distributions]('+raw+'decoder-and-process-tails.png)\n\n| Required outcome | Observed result | Evidence | Remaining work |\n| --- | --- | --- | --- |\n| Reconcile outside-engine stages | Native stage timestamps form one elapsed partition. Combined transport and response intervals remain explicit. | [Per-request analysis]('+link+'initial-accepted-20261221/analysis.json) | Resolve combined mechanisms independently; same-token-count text control. |\n| Measure repeat variation | Ten matched starts;100 requests per format. Original interrupted block7 is excluded as a whole. | [Independent starts and coverage]('+link+'initial-accepted-20261221/coverage-audit.json) | Any permitted independent confirmation. |\n| Check changes | Pixel-identical PNG and binary-envelope controls use separate process CPU measurements and corrected paired tests. | [Full report]('+link+'README.md) | Preserve unresolved scheduling and transport effects. |\n| Preserve commands and data | Raw requests, original attempts, reference streams, hashes and scripts are committed. | [Archive index]('+link+'archive-index.json) | None for this initial comparison. |\n\n**Deadline misses:** '+misses+'. All100 scheduled requests per format are included. T=D=20seconds is the experimental setting.\n\n'+limitations+'\n\n**Tested revisions:** original runtime d3927f1 and recovery runtime'+recovery_revision+'; the same private native binaries and per-request worker are verified by recorded hashes. Evidence commit ['+revision[:7]+'](https://github.com/pu9ak/latency-bound-inf/commit/'+revision+'). [Reproduction]('+link+'README.md). No independent confirmation starts without a fresh coordinated GPU window. No issue is closed.\n'
 body=ROOT/'initial-result-comment.md';body.write_text(comment)
 url=run(['gh','issue','comment','7','--repo','pu9ak/latency-bound-inf','--body-file',str(body)]).strip()
 save('initial-result-published',revision=revision,comment=url,contrasts=analysis['contrasts'],remaining='Independent confirmation if permitted, text control, unresolved transport attribution, other issue-specific GPU checks')
try:main()
except BaseException as exc:
 save('failed-results-preserved',error=repr(exc),traceback=traceback.format_exc());raise
