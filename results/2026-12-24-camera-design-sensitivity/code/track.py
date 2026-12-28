"""One robot RGB-D perception step at 20 Hz on one core (656x656, EdgePace case 2 size): colour mask + depth back-projection.
The steps are ours: EdgePace does not list its own. args: core seconds t0 tag"""
import sys,os,time,cv2,numpy as np
core,sec,t0=int(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]); os.sched_setaffinity(0,{core}); cv2.setNumThreads(1); N=656
rng=np.random.default_rng(0); RGB=[cv2.GaussianBlur(rng.integers(0,256,(N,N,3),dtype=np.uint8),(9,9),0) for _ in range(40)]; D=[rng.uniform(.4,1.2,(N,N)).astype(np.float32) for _ in range(40)]
u,v=np.meshgrid(np.arange(N,dtype=np.float32)-N/2,np.arange(N,dtype=np.float32)-N/2); f=600.
def step(i):
    a=RGB[i%40].copy(); d=D[i%40].copy(); h=cv2.cvtColor(a,cv2.COLOR_RGB2HSV); m=cv2.inRange(h,(20,30,30),(120,255,255)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    x=u*d/f; y=v*d/f; k=m>0; return x[k].mean(),y[k].mean(),d[k].mean()
for i in range(20): step(i)
out=[]; e=0
while e/20<sec:
    r=t0+e/20; d=r-time.monotonic()
    if d>0: time.sleep(d)
    c=time.thread_time(); step(e); out.append('%.6f,%.6f,%.3f'%(r,time.monotonic(),(time.thread_time()-c)*1e3)); e+=1
print('\n'.join(out))
