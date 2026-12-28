import subprocess as sp,time,os,csv,bisect
S='/tmp/claude-1001/s/997548036094/scratchpad'; H=os.path.expanduser('~/.cache'); A=S+'/audit'; RAW='/home/pulak/Desktop/latency-bound-inf/results/2026-12-24-camera-design-sensitivity/raw'
NEW='/data/projects/pulak/clips/outdoor-car-1080p30-5mbps.mp4'; MEVA=A+'/meva/m.mp4'
CUR=H+'/lbi-native/cameras-3bd76df5603c'; OLD=H+'/lbi-native/cameras-78675ab178d4'; STAG=A+'/cam_stagger'; PY='/data/projects/pulak/envs/lerobot/bin/python'
MEM=H+'/lbi-native/cpu_memory-b7e32b1e6b09'; CORES=list(range(4,14))
class Dram:
    def __init__(s,sec,tag): s.f=f'{RAW}/dram-{tag}.csv'; s.o=open(s.f,'w'); s.p=sp.Popen([H+'/lbi-dram-counters/dram_counters',str(sec),'5'],stdout=s.o); time.sleep(.3)
    def stop(s): time.sleep(.5); s.p.terminate(); s.p.wait(); s.o.close(); s.R=[list(map(float,l.split(','))) for l in open(s.f).read().splitlines()[1:-1] if l.count(',')==6]; s.t=[r[0] for r in s.R]
    def cpu(s,a,b):
        x,y=s.R[bisect.bisect(s.t,a)],s.R[bisect.bisect(s.t,b)-1]; return sum(y[1:3])-sum(x[1:3]) and (sum(y[1:3])-sum(x[1:3]))/(y[0]-x[0])/1e9
    def gpu(s,a,b):
        x,y=s.R[bisect.bisect(s.t,a)],s.R[bisect.bisect(s.t,b)-1]; return (sum(y[3:5])-sum(x[3:5]))/(y[0]-x[0])/1e9
def pct(v,q): v=sorted(v); return v[min(len(v)-1,int(q*len(v)))] if v else float('nan')
def cams(tag,binary,clip,n,sec=5,extra=(),cores=CORES):
    o,r=f'{RAW}/frames-{tag}.csv',f'{A}/{tag}.r'
    for f in (o,r):
        if os.path.exists(f): os.remove(f)
    p=sp.Popen([binary,'--mode','decode','--clip',clip,'--out',o,'--ready',r,'--cpus',','.join(map(str,cores)),'--streams',str(n),'--hz','30',*extra])
    while not os.path.exists(r): time.sleep(.02); assert p.poll() is None
    time.sleep(sec+.6); p.terminate(); p.wait(10); q=list(csv.DictReader(open(o))); a=min(float(x['t_release']) for x in q)+.4; b=a+sec-.4
    k=[x for x in q if a<=float(x['t_release'])<b]; ok=[x for x in k if x['outcome']=='ok']
    late=lambda x: x['outcome']!='ok' or float(x['t_done'])-float(x['t_release'])>1/30
    ep={}; [ep.__setitem__(x['epoch'],ep.get(x['epoch'],False) or late(x)) for x in k]
    return dict(a=a,b=b,frames=len(ok),cpu=[float(x['cpu_ms']) for x in ok],late=100*sum(map(late,k))/len(k),epoch=100*sum(ep.values())/len(ep))

def save(tag,header,rows):
    open(f'{RAW}/{tag}.csv','w').write(header+'\n'+''.join(','.join(map(str,r))+'\n' for r in rows))
