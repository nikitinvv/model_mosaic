# Berea sandstone core, 3 cm diameter, 1.889 µm pixel (tomo_00115)

![Reconstruction overview](rec12_summary.png)

Pore structure controls fluid flow in rocks, which matters for groundwater and contaminant transport, hydrocarbon recovery, and CO₂ storage. Digital rock models need µm resolution over industry-standard 3 cm cores, which conventional laboratory micro-CT cannot reach. Berea sandstone is an established benchmark in experimental rock physics.

## Scanning

| | |
|---|---|
| Beamline | APS 19-BM, FACT micro-CT (proposal 1026094) |
| Energy | > 70 keV (Ge filter) |
| Pixel size | 1.889 µm |
| Sample–detector distance | 604 mm |
| Detector frame | 2748 × 8192 px, uint16 |
| Projections | 18001 over 360° (0.02° step), about 20 fps |
| Exposure | 25 ms (inner column), 15 ms (outer column) |
| Flats / darks | 20 flats, 10 darks at the start of each scan |
| Time per scan | 15.8 min |

The core is wider than the detector field of view, so it was scanned as a mosaic of off-axis 360° scans, two columns (inner and outer) at each height, in two series that overlap by one height:

| Series | Scans | Layout | Acquisition | Raw data |
|---|---|---|---|---|
| full | 082–103 | 11 heights × 2 columns | 5.9 h | 17.9 TB |
| full2 | 104–121 | 9 heights × 2 columns | 4.8 h | 14.6 TB |

**Total: 40 scans, 10.7 h, 32.5 TB of raw data.**

## Reconstruction

Each series was dark/flat corrected, ring-filtered, stitched, folded from 360° to 180° and reconstructed with Paganin phase retrieval (α = 1e-4) and FBP (ramp filter). The two reconstructions were registered (full2 at dz 21173, dy −2, dx −266 voxels relative to full) and joined into **rec12: 40859 × 20852 × 21116 voxels, 77.2 × 39.4 × 39.9 mm, 72.0 TB float32**, with a linear blend over slices 21573–22573 and per-slice brightness normalisation.

## Folders

| Folder | Content | Pixel | Size |
|---|---|---|---|
| `rec12/` | rec12, 72 parts of 568 slices (part 72: 531) | 1.889 µm | 72.0 TB |
| `rec12_bin2x2/` | rec12 binned 2×2×2, 9 parts of 2270 slices (part 9: 2269) | 3.78 µm | 9.0 TB |
| `rec12_bin4x4/` | rec12 binned 4×4×4, one file | 7.56 µm | 1.1 TB |
| `raw/` | raw scans of both series + `.config` per scan | 1.889 µm | 32.5 TB |
| `raw_bin2x2/` | raw scans, detector binned 2×2 | 3.78 µm | 8.1 TB |
| `raw_bin4x4/` | raw scans, detector binned 4×4 | 7.56 µm | 2.0 TB |

Reconstruction parts are named `..._partNN_zAAAAA-BBBBB.h5` (slices AAAAA–BBBBB of the full volume, inclusive). Each part is a standalone HDF5 file with `exchange/data` (z, y, x, float32) and the attributes `part`, `nparts`, `z_start`, `z_end` (exclusive) and `full_shape`.

Raw scans `big_sandstone_full_NNN.h5` / `big_sandstone_full2_NNN.h5` contain `exchange/data` (18001 × 2748 × 8192, uint16), `data_white`, `data_dark`, `theta` (degrees) and the acquisition metadata. Binned scans (`_bin2x2`, `_bin4x4`) have projections, flats and darks binned and all angles and metadata kept.

## Processing code

- https://github.com/nikitinvv/sandstone_tomobank — single-GPU scripts that reproduce rec12 from the raw (or binned raw) scans
- https://github.com/nikitinvv/model_mosaic — the multi-GPU pipeline used for the published volumes
