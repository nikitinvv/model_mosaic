"""Register hr (Orca, 0.456) frame at angle 0 onto the low-res (Vieworks, 1.88) frame: camera offset in px/mm."""
import h5py, numpy as np
from scipy.ndimage import zoom, gaussian_filter
D="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/"
def norm(fn,k=0):
    f=h5py.File(D+fn); fl=np.median(f["exchange/data_white"][:5].astype(np.float32),0)
    dk=np.median(f["exchange/data_dark"][:3].astype(np.float32),0) if f["exchange/data_dark"].shape[0] else 0
    return -np.log(np.clip((f["exchange/data"][k].astype(np.float32)-dk)/np.maximum(fl-dk,1),1e-3,None))
lo=norm("mouse_brain_L3_r1_s1_221.h5")                 # Y=-0.5
hr=norm("mouse_brain_hr_z600_L1_r1_s1_057.h5")          # Y=-1.5 (file) 
s=0.456/1.8797
B=4
hs=gaussian_filter(zoom(gaussian_filter(hr,2),s/B,order=1),1)
lo=gaussian_filter(lo[:lo.shape[0]//B*B,:lo.shape[1]//B*B].reshape(lo.shape[0]//B,B,lo.shape[1]//B,B).mean((1,3)),1)
print(hs.shape, lo.shape)
hs=hs-hs.mean(); best=(-9,0,0)
H,W=lo.shape; h,w=hs.shape; print(lo.shape,hs.shape)
for y0 in range(0,H-h,2):
    for x0 in range(0,W-w,2):
        t=lo[y0:y0+h,x0:x0+w]; t=t-t.mean()
        c=(t*hs).sum()/np.sqrt((t*t).sum()*(hs*hs).sum())
        if c>best[0]: best=(c,y0,x0)
c,y0,x0=best
y0*=B;x0*=B;h*=B;w*=B
print("ncc %.3f  hr frame top-left in lowres px: row %d col %d"%(c,y0,x0))
# centre of hr frame in low-res coordinates
print("hr centre in lowres: row %.1f (lowres centre 1373.5), col %.1f (2815.5)"%(y0+h/2,x0+w/2))
print("predicted row for sigma=+1: %.1f"%(1373.5+(-1.5+0.5)/0.0018797*-1*-1))
