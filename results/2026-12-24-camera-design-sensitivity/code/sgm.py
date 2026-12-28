"""OpenCV semi-global stereo matching (Ripple's SGM task) at 10 Hz on one or more cores, with and without memory load."""
import sys,os,time,cv2,numpy as np
cores=[int(c) for c in sys.argv[1].split(',')]; sec,t0=float(sys.argv[2]),float(sys.argv[3]); os.sched_setaffinity(0,set(cores)); cv2.setNumThreads(len(cores))
rng=np.random.default_rng(0); W,H=1242,375
L=cv2.GaussianBlur(rng.integers(0,256,(H,W+200),dtype=np.uint8),(5,5),0); P=[(L[:,i:i+W].copy(),L[:,i+30:i+30+W].copy()) for i in range(8)]
s=cv2.StereoSGBM_create(0,128,5,P1=200,P2=800,mode=int(sys.argv[4]) if len(sys.argv)>4 else cv2.STEREO_SGBM_MODE_SGBM)
for i in range(4): s.compute(*P[i])
out=[];e=0
while e/10<sec:
    r=t0+e/10; d=r-time.monotonic()
    if d>0: time.sleep(d)
    a=time.monotonic(); s.compute(*P[e%8]); b=time.monotonic(); out.append('%.6f,%.6f,%.2f'%(r,b,(b-a)*1e3)); e+=1
print('\n'.join(out))
