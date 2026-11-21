import numpy as np, tifffile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
fig,ax=plt.subplots(2,4,figsize=(32,16))
for j,k8 in enumerate([60,460,1060,1740]):
    ax[0,j].imshow(tifffile.imread(f"{M}/rec_bin8x8_crop_brain_8bit/rec_{k8:05d}.tiff"),cmap="gray",vmin=0,vmax=255); ax[0,j].set_title(f"bin8 brain {k8}")
    ax[1,j].imshow(tifffile.imread(f"{M}/rec_bin4x4_crop_brain_8bit/rec_{2*k8:05d}.tiff"),cmap="gray",vmin=0,vmax=255); ax[1,j].set_title(f"bin4 brain {2*k8}")
plt.tight_layout(); plt.savefig(W+"/check_bin4.png",dpi=25)
a=tifffile.imread(f"{M}/rec_bin4x4_crop_8bit/rec_01000.tiff"); print(a.shape,a.dtype,a.min(),a.max())
