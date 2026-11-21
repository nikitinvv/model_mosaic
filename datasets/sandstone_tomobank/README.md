# Berea sandstone: processing code

Code that reconstructs the Berea sandstone core (3 cm diameter, 1.889 µm pixel,
APS 19-BM) from the raw scans to the stitched volume `rec12.h5`. It runs on a
single GPU and works with the full-resolution raw data or with the binned
(2 × 2, 4 × 4) raw files.

## Data

The core was scanned as a mosaic of off-axis 360° scans: two columns (inner
and outer) at each height, in two series.

| Series | Scans | Layout |
|---|---|---|
| full | `big_sandstone_full_082` … `_103` | 11 heights × 2 columns |
| full2 | `big_sandstone_full2_104` … `_121` | 9 heights × 2 columns |

Each scan: 18001 projections over 360°, detector 2748 × 8192 px, plus 20 flats
and 10 darks. Binned files (`..._bin2x2.h5`, `..._bin4x4.h5`) have the same
angles and flats with the detector pixels averaged.

## Requirements

- NVIDIA GPU (24 GB or more recommended for binning 1 and 2)
- Python 3 with `numpy`, `scipy`, `h5py`, `cupy`, `pywt`
- [tomocupy](https://github.com/tomography/tomocupy) (ring removal and the
  Fourier-based FBP)
- For full-resolution data only: `tomocupy1d` for widths over 16384 px

## Choosing the binning

| `--bin` | raw files used | pixel | stitched / paganin per series | rec12 | practical on |
|---|---|---|---|---|---|
| 4 | `*_bin4x4.h5` (50 GB each) | 7.56 µm | ~1 TB | ~1 TB | a workstation |
| 2 | `*_bin2x2.h5` (200 GB each) | 3.78 µm | ~4.5 TB | ~9 TB | a workstation with large disks |
| 1 | `*.h5` (812 GB each) | 1.889 µm | ~18 TB | ~72 TB | a cluster or a lot of patience |

Start with `--bin 4`.

## Running

Everything at once:

```bash
RAW=/path/to/raw OUT=/path/to/output BIN=4 bash run_all.sh
```

Or step by step, for each series (`full`, then `full2`):

```bash
python stitch.py  --series full --raw-dir RAW --out OUT/full --bin 4   # stitched.h5
python paganin.py --out OUT/full                                     # paganin.h5
python fbp.py     --out OUT/full                                     # rec.h5
```

and then the join:

```bash
python join.py register --full OUT/full/rec.h5 --full2 OUT/full2/rec.h5
python join.py build    --full OUT/full/rec.h5 --full2 OUT/full2/rec.h5 --out OUT/rec12.h5
```

Each step continues where it stopped if it is interrupted. To try the chain
quickly, `stitch.py --rows R0 R1` processes only a band of rows.

## What each step does

| Step | File | Processing |
|---|---|---|
| 1 | `stitch.py` | dezinger; dark/flat correction with flats interpolated between this scan's and the next scan's; wavelet-Fourier ring removal; tiles blended with a smootherstep across the overlaps; 360° → 180° fold about the rotation axis |
| 2 | `paganin.py` | Paganin phase retrieval (α = 1e-4, 70 keV, 0.6 m), edge padding as in tomocupy, −log |
| 3 | `fbp.py` | filtered back-projection (ramp filter), tomocupy's Fourier-based method |
| 4 | `join.py` | 3D shift of full2 relative to full by phase correlation; joined volume with per-slice normalisation and a linear blend over the overlap |

All acquisition and processing parameters (tile positions, rotation axes,
flat exposure ratios, Paganin settings, the join shift) are in `params.py`.

## Output

`rec12.h5`, dataset `exchange/data` (z, y, x), float32. At full resolution it is
40859 × 20852 × 21116 voxels (77.2 × 39.4 × 39.9 mm).
