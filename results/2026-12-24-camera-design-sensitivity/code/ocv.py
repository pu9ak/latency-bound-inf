"""k OpenCV streams on one core at 30 Hz: VideoCapture (CPU decode to BGR), gray, absdiff, threshold, region counts.
args: core, streams, clip, seconds, t0 -> one CSV line per stream and frame: release, done, cpu_ms"""
import sys,os,time,cv2
core,n,clip,sec,t0,phase=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],float(sys.argv[4]),float(sys.argv[5]),int(sys.argv[6])
os.sched_setaffinity(0,{core}); cv2.setNumThreads(1)
def frames(i):
    c=cv2.VideoCapture(clip,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    for _ in range(5+(phase+i)*13%55): c.read()
    while True:
        ok,f=c.read()
        if not ok: c=cv2.VideoCapture(clip,cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1]); ok,f=c.read(); assert ok
        yield f
G=[frames(i) for i in range(n)]; prev=[None]*n; out=[]
for i in range(n): next(G[i])
assert time.monotonic()<t0,'late start'
e=0
while e/30<sec:
    r=t0+e/30; d=r-time.monotonic()
    if d>0: time.sleep(d)
    for k in range(n):
        c=time.thread_time(); f=next(G[k]); g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY)
        if prev[k] is not None:
            x=cv2.absdiff(g,prev[k]); _,m=cv2.threshold(x,15,255,cv2.THRESH_BINARY)
            [cv2.countNonZero(m[a:a+540,b:b+960]) for a in(0,540) for b in(0,960)]
        prev[k]=g; out.append('%.6f,%.6f,%.3f'%(r,time.monotonic(),(time.thread_time()-c)*1e3))
    e+=1
print('\n'.join(out))
