import sys, h5py, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
D="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/"
fs=sys.argv[1:]
fig,ax=plt.subplots(len(fs),2,figsize=(14,3.5*len(fs)))
for j,fn in enumerate(fs):
    f=h5py.File(D+fn); d=f["exchange/data"]; th=f["exchange/theta"][:]
    NT,H,W=d.shape; i180=int(np.argmin(abs(th-180)))
    r0,r1=300,min(2000,H-100)
    dk=f["exchange/data_dark"][:,r0:r1].astype(np.float32).mean(0) if f["exchange/data_dark"].shape[0] else 0
    fl=np.maximum(f["exchange/data_white"][:,r0:r1].astype(np.float32).mean(0)-dk,1)
    P=[-np.log(np.maximum((d[i,r0:r1].astype(np.float32)-dk)/fl,1e-3)).mean(0) for i in (0,i180)]
    ax[j,0].plot(P[0],label="0"); ax[j,0].plot(P[1][::-1],label="180 mirrored"); ax[j,0].set_title(fn+" theta %.2f"%th[i180]); ax[j,0].legend()
    p0,p1=(x-uniform_filter1d(x,101) for x in P)
    cs=np.arange(0,2*W,2); cost=[]
    for c2 in cs:
        x=np.arange(W); xm=c2-x; ok=(xm>=0)&(xm<W)
        cost.append(np.mean((p0[x[ok]]-p1[xm[ok]])**2) if ok.sum()>800 else np.nan)
    ax[j,1].plot(cs/2,cost); ax[j,1].set_xlabel("axis column (needs >=800px overlap)")
plt.tight_layout(); plt.savefig("/data2/axis_curve.png",dpi=60)
