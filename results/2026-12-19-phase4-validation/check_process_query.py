"""CPU cost of100 actual co-tenant queries, not100 inference requests."""
import json,resource,time
from pathlib import Path
from harness.device import gpu_co_tenants

rows=[]
for i in range(100):
    c0=resource.getrusage(resource.RUSAGE_CHILDREN)
    p0=time.process_time_ns();w0=time.monotonic_ns()
    found=gpu_co_tenants(set())
    w1=time.monotonic_ns();p1=time.process_time_ns()
    c1=resource.getrusage(resource.RUSAGE_CHILDREN)
    rows.append(dict(query=i,child_cpu_us=((c1.ru_utime+c1.ru_stime)-(c0.ru_utime+c0.ru_stime))*1e6,
                     python_cpu_ns=p1-p0,elapsed_ns=w1-w0,gpu_holders=len(found)))
Path(__file__).with_name('process-query-cost.json').write_text(json.dumps(dict(
    n=100,denominator='one completed nvidia-smi process per query, not one inference request',
    method='RUSAGE_CHILDREN delta around exactly one waited child in a single-purpose process; parent uses PROCESS_CPUTIME.',
    scope='Diagnostic helper calibration under owned satellite trace. Does not measure persistent sampler CPU per inference.',
    rows=rows),indent=2)+'\n')
print('Recorded100 co-tenant-query child/parent CPU measurements.')
