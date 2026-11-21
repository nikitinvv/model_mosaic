"""Remove the container: 0 outside the wall's inner surface (circle fitted per
height, centre drifts ~15 px); liquid and sample are kept.  Also a comparison
figure: original | brain only (liquid removed) | container removed."""
import glob, os, sys, numpy as np, tifffile, matplotlib
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
SRC, BR, OUT = M+"/rec_bin8x8", M+"/rec_bin8x8_brain", M+"/rec_bin8x8_nocontainer"
WALL = float(os.environ.get("WALL", 65))        # outer radius - WALL = cut radius
fit=np.load(W+"/wall_outer.npy")                  # z, cx, cy, Rout every 12 slices
fs=sorted(glob.glob(SRC+"/rec_*.tiff")); nz=len(fs)
zz=np.arange(nz)
# smooth the fit (quadratic in z), ignore the ends where the wall edge is unreliable
g=(fit[:,0]>100)&(fit[:,0]<1780)
cx=np.polyval(np.polyfit(fit[g,0],fit[g,1],2),zz); cy=np.polyval(np.polyfit(fit[g,0],fit[g,2],2),zz)
Ro=np.polyval(np.polyfit(fit[g,0],fit[g,3],2),zz); Rc=Ro-WALL
print("cut radius %.0f..%.0f, centre x %.0f..%.0f y %.0f..%.0f"%(Rc.min(),Rc.max(),cx.min(),cx.max(),cy.min(),cy.max()))
yy,xx=np.mgrid[:1536,:1536].astype(np.float32)
os.makedirs(OUT,exist_ok=True)
def one(z):
    a=tifffile.imread(fs[z]); keep=(yy-cy[z])**2+(xx-cx[z])**2 < Rc[z]**2
    tifffile.imwrite(f"{OUT}/rec_{z:05d}.tiff", np.where(keep,a,0).astype(np.float32))
list(ThreadPoolExecutor(32).map(one,range(nz)))
print("wrote",nz,"to",OUT)
lo,hi=-6e-6,5.1e-5
ks=[169,282,846,1410,1692,1786]
fig,ax=plt.subplots(len(ks)+2,3,figsize=(18,6*(len(ks)+2)))
rd=lambda d,z: tifffile.imread(f"{d}/rec_{z:05d}.tiff")
for row,k in zip(ax,ks):
    for a,d,t in zip(row,[SRC,BR,OUT],["original","brain only (liquid removed)","container removed"]):
        a.imshow(rd(d,k),cmap="gray",vmin=lo,vmax=hi); a.set_title(f"{t}, slice {k}"); a.axis("off")
def sec(d,axis):
    return np.stack([ (rd(d,z)[768] if axis=="XZ" else rd(d,z)[:,768]) for z in range(0,nz,2)])
for row,axis in zip(ax[len(ks):],["XZ","YZ"]):
    for a,d,t in zip(row,[SRC,BR,OUT],["original","brain only","container removed"]):
        a.imshow(sec(d,axis),cmap="gray",vmin=lo,vmax=hi,aspect=2); a.set_title(f"{t}, {axis}"); a.axis("off")
plt.tight_layout(); plt.savefig(W+"/compare.png",dpi=35)
