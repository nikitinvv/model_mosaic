import glob, numpy as np, tifffile
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final3.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
def f(k):
    a=tifffile.imread(fs[k]); s=ndi.gaussian_filter(a,3); m=mask[k].copy(); m[:,:700]=False
    edge=m&~ndi.binary_erosion(m,iterations=12)
    d=edge&(s<3.8e-5)
    # only blobs of dark rim (attachments), not scattered px
    lab,n=ndi.label(d); sz=np.bincount(lab.ravel()); sz[0]=0
    return int(sz[sz>=150].sum())
ks=list(range(280,1400,10))
r=list(ThreadPoolExecutor(32).map(f,ks))
for k,v in zip(ks,r):
    if v: print(k,v)
