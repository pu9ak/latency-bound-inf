import sys; sys.path.insert(0,'/tmp/claude-1001/s/997548036094/scratchpad/audit')
import lib2; from lib2 import *
lib2.RAW=lib2.A='/tmp/claude-1001/s/997548036094/scratchpad/newcam'
B,M,O=sys.argv[1],'/data/projects/pulak/clips/meva-g424-1080p30.mp4','/data/projects/pulak/clips/outdoor-car-1080p30-5mbps.mp4'
def cams2(tag,mode,clip,n,sec):
    o,r=f'{lib2.A}/f-{tag}.csv',f'{lib2.A}/{tag}.r'
    for f in (o,r):
        if os.path.exists(f): os.remove(f)
    g=lambda: next((l for l in sp.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True).stdout.split() if int(l)==p.pid),None)
    s=time.monotonic(); p=sp.Popen([B,'--mode',mode,'--clip',clip,'--out',o,'--ready',r,'--cpus',','.join(map(str,CORES)),'--streams',str(n)],stdout=sp.DEVNULL)
    while not os.path.exists(r): time.sleep(.02); assert p.poll() is None
    load=time.monotonic()-s; time.sleep(1); gpu=g(); time.sleep(sec-.4); p.terminate(); p.wait(10); q=list(csv.DictReader(open(o))); a=min(float(x['t_release']) for x in q)+.4; b=a+sec-.4
    k=[x for x in q if a<=float(x['t_release'])<b]; ok=[x for x in k if x['outcome']=='ok']; lat=[(float(x['t_done'])-float(x['t_release']))*1e3 for x in k]
    ep={}; [ep.__setitem__(x['epoch'],ep.get(x['epoch'],False) or x['outcome']!='ok' or l>1000/30) for x,l in zip(k,lat)]
    return a,b,len(ok),[float(x['cpu_ms']) for x in ok],lat,100*sum(ep.values())/len(ep),load,p.returncode,gpu,[int(x['active']) for x in ok[:3]]
d=Dram(60,'cmp'); t=time.monotonic(); time.sleep(1.2); idle=(t,time.monotonic()); R=[]
for tag,mode,clip,n in [('decoded','decoded',M,14),('hardware','hardware',M,14),('decoded2','decoded',M,14),('hardware2','hardware',M,14),('software30','software',O,30)]: R.append((tag,n,cams2(tag,mode,clip,n,4.5)))
d.stop(); base,bg=d.cpu(*idle),d.gpu(*idle)
for tag,n,(a,b,k,c,l,e,load,rc,gpu,act) in R: g=d.cpu(a,b)-base; print('%-11s %d streams: CPU %.1f GB/s (%.0f MB/frame), other +%.1f; cpu ms p50 %.1f p99 %.1f; latency p99 %.1f max %.1f ms; periods missed %.1f%%; start %.1f s; exit %s; on GPU %s; active %s'%(tag,n,g,g*1e3*(b-a)/k,d.gpu(a,b)-bg,pct(c,.5),pct(c,.99),pct(l,.99),max(l),e,load,rc,bool(gpu),act))
