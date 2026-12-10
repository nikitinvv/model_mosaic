import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
v=np.load("/local/vnikitin_v4.npy")          # every 4th slice, full xy (1536)
nz=len(v); ang=np.linspace(0,2*np.pi,360,endpoint=False); rr=np.arange(500,768,0.5)
res=[]
for k in range(0,nz,3):
    s=ndi.gaussian_filter(v[k],2)
    X=768+np.outer(np.cos(ang),rr); Y=768+np.outer(np.sin(ang),rr)
    P=ndi.map_coordinates(s,[Y,X],order=1)          # (ang, r)
    # outer edge: last r with value > 1.5e-5
    above=P>1.5e-5
    ro=np.array([rr[np.where(a)[0][-1]] if a.any() else np.nan for a in above])
    ok=np.isfinite(ro)
    # circle fit to outer edge points
    x=768+ro[ok]*np.cos(ang[ok]); y=768+ro[ok]*np.sin(ang[ok])
    A=np.c_[2*x,2*y,np.ones(ok.sum())]; b=x**2+y**2
    cx,cy,c=np.linalg.lstsq(A,b,rcond=None)[0]; R=np.sqrt(c+cx**2+cy**2)
    res.append((k*4,cx,cy,R))
res=np.array(res); np.save(W+"/wall_outer.npy",res)
for row in res[::6]: print("z %4d cx %.1f cy %.1f Rout %.1f"%tuple(row))
# radial profile around fitted center for a mid slice
k=230; z,cx,cy,R=min(res,key=lambda t:abs(t[0]-k*4))
s=ndi.gaussian_filter(v[k],1); yy,xx=np.mgrid[:1536,:1536]; r=np.hypot(yy-cy,xx-cx)
prof=ndi.mean(s,np.round(r).astype(int),np.arange(560,780))
print("profile around center, slice",k*4, "Rout",round(R,1))
print(" ".join(f"{560+i}:{p*1e5:.2f}" for i,p in enumerate(prof) if i%4==0))
