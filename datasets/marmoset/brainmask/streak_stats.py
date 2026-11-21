import glob, numpy as np, tifffile
from scipy import ndimage as ndi
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final2.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
for k in (140,160,180,200):
    a=tifffile.imread(fs[k]); s=ndi.gaussian_filter(a,2); inside=a!=0
    air=inside&(s<1.5e-5); da=ndi.distance_transform_edt(~air)
    st=mask[k]&(da<150)&(da>20)                     # streak part near the bubble
    core=ndi.distance_transform_edt(mask[k])>40      # deep inside the blob
    # local texture: std of unsmoothed image in 9x9
    m1=ndi.uniform_filter(a,9); m2=ndi.uniform_filter(a*a,9); sd=np.sqrt(np.maximum(m2-m1*m1,0))
    liq=inside&~ndi.binary_dilation(mask[k],iterations=20)&(da>40)
    f=lambda x,sel: np.percentile(x[sel],[10,50,90]) if sel.any() else [0,0,0]
    print(k,"streak s",np.round(np.array(f(s,st))*1e5,2),"blob s",np.round(np.array(f(s,core))*1e5,2),"liq s",np.round(np.array(f(s,liq))*1e5,2))
    print("   sd streak",np.round(np.array(f(sd,st))*1e6,2),"blob",np.round(np.array(f(sd,core))*1e6,2),"liq",np.round(np.array(f(sd,liq))*1e6,2))
