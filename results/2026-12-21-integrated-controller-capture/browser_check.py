import json,subprocess,time,urllib.request
from pathlib import Path
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).parent;REPO=Path('/home/pulak/Desktop/latency-bound-inf-phase4')
with (ROOT/'serve.log').open('w') as log:
 server=subprocess.Popen([str(REPO/'.venv/bin/python'),'-m','visualizer.serve','--profiles',str(ROOT/'profiles'),'--port','18786'],cwd=REPO,stdout=log,stderr=subprocess.STDOUT)
checks=[];errors=[]
try:
 for _ in range(100):
  try:urllib.request.urlopen('http://127.0.0.1:18786/api/bundles');break
  except OSError:time.sleep(.1)
 with sync_playwright() as p:
  browser=p.chromium.launch();page=browser.new_page(viewport={'width':1500,'height':1100})
  page.on('pageerror',lambda e:errors.append(str(e)))
  for folder in sorted((ROOT/'profiles').iterdir()):
   b=json.loads((folder/'bundle.json').read_text());assert b['meta']['run_id']==folder.name
   page.goto('http://127.0.0.1:18786/#'+folder.name);page.wait_for_selector('#bundle:not([hidden])');page.wait_for_timeout(300)
   options=page.locator('#frame-select option').count();assert options==len(b['frames'])
   assert page.locator('#kernels tbody tr').count()>0
   page.screenshot(path=str(ROOT/(folder.name+'.png')),full_page=True)
   checks.append(dict(run_id=folder.name,frames=options,frame_match=b['frame_match'],viewer_opened=True,original_audit_valid=True,source_schema_version=b['meta'].get('record_schema_version')))
  assert not errors,errors
  browser.close()
finally:
 server.terminate();server.wait(timeout=10)
 (ROOT/'browser-audit.json').write_text(json.dumps(dict(checks=checks,page_errors=errors),indent=2)+'\n')
print(json.dumps(checks,indent=2))
