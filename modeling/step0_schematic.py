#!/usr/bin/env python
"""Mosaic scan schematic for the experimental setup.

The detector is fixed at 3072 x 3072 px @ 6.5/9 = 0.7222 µm (2.22 x 2.22 mm
FOV) and the reconstruction voxel equals the detector pixel, for every --ups.
What --ups scales is the SAMPLE: its extent grows by UPS, so a bigger sample
needs more x-tiles, more z-positions and proportionally more angles.  The
⌀32 mm sample of the real experiment lands at UPS=16 with this pixel.

Sample cylinder rotates about the vertical axis.
Angles-per-scan follows the pipeline grid PIPELINE_N = 3072·UPS
(N_HALF = 3·N/4 over 180°, NTHETA = 2·N_HALF over 360°), so each doubling
of UPS doubles the angle count.

360-deg extended-FOV mosaic:
  - rotation axis fixed at horizontal centre
  - tile 0 has the rotation axis AXIS_INSET (=400) px INSIDE its left border
    (tile + its 180-deg mirror overlap by 2*AXIS_INSET, giving a clean
    central disk in virtual radial coverage)
  - tiles 1..N are shifted in +x by (DET_W - OVERLAP) each => concentric
    annuli in virtual (r, phi) sample space
  - number of x-tiles auto-computed to cover the full sample radius
Detector height < sample height => z-stacking required, drawn as a side view.

Produces:
  mosaic_schematic.png    figure
  mosaic_positions.txt    x tile-origin list (physical detector px)
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Wedge, FancyArrowPatch

#
def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ups",  type=int, default=1,
                   help="pipeline upsample factor (matches step1_upsample --ups). "
                        "The detector (3072×3072 @ 0.7222 µm) and the voxel are "
                        "fixed; UPS scales the SAMPLE, hence the tile count. "
                        "Need not be a power of two: 12 is a valid size.")
    p.add_argument("--path", default="/data2/brain_sym_mosaic",
                   help="base directory (positions txt is written here)")
    return p.parse_args()


_A = _parse_args()
UPS  = _A.ups
BASE = _A.path

# --- physical geometry (source of truth) --------------------------------
# The detector is FIXED at 3072 × 3072 px, 6.5 µm scintillator pixel imaged
# through 9× optics => 0.7222 µm/px, a 2.219 × 2.219 mm FOV.  The pipeline
# voxel equals the detector pixel, for EVERY UPS -- there is no REF_UPS
# scaling any more.
# step00 crops the source TIFF to 2560^3 and upsamples to init.h5 (3072^3);
# step1 further upsamples voxel-wise by UPS to big{UPS}x = (3072·UPS)^3.
#     pipeline voxel     = 0.7222 µm            (constant)
#     pipeline dataset   = (3072·UPS)^3 voxels, physical extent
#                        = 3072·UPS · 0.7222 µm = 2.219·UPS mm  (grows)
# Sample = cylinder of ≈0.95·N diameter with ~50 air voxels at each end
# of z (both boundaries have a cosine taper for smooth transition to air):
#     SAMPLE_D_PX = 2918·UPS  (0.95·3072 = 2918.4, ≈ 2.11 mm at UPS=1)
#     SAMPLE_H_PX = 2972·UPS  (3072 − 2·50 = 2972, ≈ 2.15 mm at UPS=1)
# What --ups scales is the SAMPLE: its px extent grows by UPS, so a bigger
# sample needs more x-tiles and more z-positions to cover, and proportionally
# more angles.  The ⌀32 mm sample of the real experiment is UPS=16 here.
DETECTOR_W_PX          = 3072            # physical detector, px  (fixed)
DETECTOR_H_PX          = 3072            #                        (fixed)
DETECTOR_PIXEL_UM      = 6.5 / 9         # 6.5 µm pixel / 9× optics (fixed)

PIXEL_UM     = DETECTOR_PIXEL_UM                       # pipeline voxel µm
VOXEL_UM     = PIXEL_UM
DET_W        = DETECTOR_W_PX             # detector px, independent of UPS
DET_H        = DETECTOR_H_PX
OVERLAP      = 400                       # x-tile overlap, det px (289 µm)
AXIS_INSET   = 400                       # rotation-axis inset, det px
Z_OVERLAP    = 400                       # z-tile overlap, det px

# Sample cylinder centered in the (3072·UPS)^3 dataset (2.219·UPS mm cube).
#   diameter: 0.95·3072 = 2918.4 → 2918·UPS voxels (mask in step00 uses
#             CROP-grid --circle-diam=2432, which after 2560→3072 upsample
#             gives 2432·(3072/2560) = 2918.4 pipeline voxels)
#   height:   3072 − 2·50 = 2972·UPS voxels (step00 --z-pad=42 in CROP
#             grid → ~50 in OUT grid → 2971 sample voxels in init.h5)
# PIPELINE_N is the grid EVERY other step assumes (iohdf5.layout, step4's
# positions-header guard, step6's stitch canvas).  It must stay 3072·UPS.
PIPELINE_N    = 3072 * UPS
SAMPLE_D_PX   = 2918 * UPS
SAMPLE_H_PX   = 2972 * UPS
SAMPLE_D_MM   = SAMPLE_D_PX * VOXEL_UM * 1e-3          # ≈ 16.9 mm at UPS=8
SAMPLE_H_MM   = SAMPLE_H_PX * VOXEL_UM * 1e-3          # ≈ 17.2 mm at UPS=8

# Angle counts.  Tomography (step2/step3) samples 180° with N_HALF = 3·N/4
# angles (Nyquist-scaled).  step4 fabricates a 360° tile-scan from
# data.h5's mirror crop, so each tile file carries NTHETA = 2·N_HALF =
# 3·N/2 frames over the full 360°.
# N_HALF follows the pipeline grid PIPELINE_N (= 3072·UPS), so each doubling
# of the sample extent doubles the angles needed to keep the 180° sampling at
# Nyquist.
N_HALF            = 3 * PIPELINE_N // 4
NTHETA            = 2 * N_HALF
MAX_DRAWN_SPOKES  = 64
FPS               = 70.0     # detector frame rate, frames/s
ANG_MAX           = 360


def px_to_mm(v):
    return v * PIXEL_UM * 1e-3


def mm_to_px(v):
    return v / (PIXEL_UM * 1e-3)


def compute_x_layout(sample_r_px: float):
    """x_axis (px, ref=0), tile origins (physical detector px), and virtual
    radial coverage (r_in, r_out): tile 0 is a disk, tiles 1..N annuli."""
    step   = DET_W - OVERLAP
    r0_max = DET_W - AXIS_INSET
    if r0_max >= sample_r_px:
        n_shifts = 0
    else:
        n_shifts = int(np.ceil((sample_r_px - r0_max) / step))
    n_tiles = n_shifts + 1
    x_axis = 0.0
    origins = np.empty(n_tiles)
    origins[0] = x_axis - AXIS_INSET
    for i in range(1, n_tiles):
        origins[i] = origins[i - 1] + step
    r_in  = np.zeros(n_tiles)
    r_out = np.empty(n_tiles)
    r_out[0] = r0_max
    for i in range(1, n_tiles):
        r_in[i]  = origins[i] - x_axis
        r_out[i] = r_in[i] + DET_W
    return x_axis, origins, r_in, r_out


def compute_z_stack(sample_h_px: float):
    """Uniform-step z-positions with symmetric overshoot on top and bottom
    so that EVERY neighbouring pair (including the last one) has the same
    Z_OVERLAP.  z0 starts at -overshoot; z_{N-1} ends at sample_h_px + overshoot."""
    step_z = DET_H - Z_OVERLAP
    if sample_h_px <= DET_H:
        overshoot = (DET_H - sample_h_px) / 2.0
        return np.array([-overshoot]), overshoot
    n_z = int(np.ceil((sample_h_px - DET_H) / step_z)) + 1
    total_span = n_z * DET_H - (n_z - 1) * Z_OVERLAP
    overshoot = (total_span - sample_h_px) / 2.0
    positions = -overshoot + np.arange(n_z) * step_z
    return positions, overshoot


def compute_tile_placements(NZ: int, N: int,
                            det_h: int, det_w: int,
                            z_pad: int,
                            x_origins, z_positions):
    """Per-tile direct placement in big-projection pixel coords.

    Detector footprint of tile (zi, xi) is (det_h, det_w) centered at
    (z_center, x_center) — the DIRECT placement (angles [0°, 180°)).
    crop_{top,bottom,left,right} trim the parts of that footprint that
    fall outside [0, NZ) x [0, N).

    The MIRROR placement (used for angles [180°, 360°) via the
    parallel-beam identity proj(θ, x) = proj(θ+π, N-1-x)) is derived
    from the direct one at read time — it has the same z_center and
    x_center_mir = N - x_center; z-crops are shared, x-crops swap
    under the h-flip.  We don't store it in the txt file because it
    carries no independent information.

    z_pad shifts schematic-z (sample-top origin) to big-projection row 0;
    N/2 shifts schematic-x (rotation-axis origin) to big-projection col 0.
    """
    placements = []
    for zi, zpos in enumerate(z_positions):
        z_start_full = int(round(zpos)) + z_pad
        z_center     = z_start_full + det_h // 2
        crop_top     = max(0, -z_start_full)
        crop_bottom  = max(0, z_start_full + det_h - NZ)
        for xi, xorg in enumerate(x_origins):
            x_start_full = int(round(xorg)) + N // 2
            x_center     = x_start_full + det_w // 2
            crop_left    = max(0, -x_start_full)
            crop_right   = max(0, x_start_full + det_w - N)
            placements.append(dict(
                zi=zi, xi=xi,
                z_center=z_center, x_center=x_center,
                crop_top=crop_top, crop_bottom=crop_bottom,
                crop_left=crop_left, crop_right=crop_right,
            ))
    return placements


def write_positions_file(path: str, NZ: int, N: int, det_h: int, det_w: int,
                         n_z: int, n_x: int, ntheta: int, overlap: int,
                         placements) -> None:
    """Write mosaic_positions{UPS}.txt in the schema step4/step5 consume.

    Machine-parseable header line carries big-proj dims, tile shape,
    NTHETA (tile files' 360° angle count), N_HALF (= NTHETA//2, the
    180° tomo angle count in data.h5), and OVERLAP (used by step5 as
    the tent-weight cap).  One row per tile with 8 int columns —
    only the DIRECT placement is stored; the mirror is derived at read
    time (same z_center; x_center_mir = N - x_center; z-crops shared;
    x-crops swap under the h-flip).
    """
    n_half = ntheta // 2
    header = (
        "Mosaic tile positions.\n"
        f"NZ={NZ} N={N} DET_H={det_h} DET_W={det_w} "
        f"n_z={n_z} n_x={n_x} NTHETA={ntheta} N_HALF={n_half} "
        f"OVERLAP={overlap}\n"
        "\n"
        "One row per tile — DIRECT placement only.  Mirror placement is\n"
        "derived: same z_center; x_center_mir = N - x_center; z-crops\n"
        "shared; x-crops swap under the h-flip.\n"
        "\n"
        "step4_extract crops tile data from the DIRECT footprint in data.h5\n"
        "and fabricates a 360° tile scan (NTHETA frames): the first N_HALF\n"
        "are the direct crop; the second N_HALF are the mirror crop with an\n"
        "h-flip, per proj(θ, x) = proj(θ+π, N-1-x).\n"
        "\n"
        "step6_stitch reduces back to a 180° big projection of shape\n"
        "(N_HALF, NZ, N):\n"
        "  for each output θ in [0, N_HALF):\n"
        "    place tile[θ]              at (z_center, x_center)      no flip\n"
        "    place tile[θ + N_HALF][:, :, ::-1] at (z_center, N - x_center)\n"
        "\n"
        f"Stored tile shape = ({det_h}-crop_top-crop_bottom, "
        f"{det_w}-crop_left-crop_right).\n"
        "In big projection, direct tile occupies:\n"
        f"  rows [z_center - {det_h}/2 + crop_top,  "
        f"z_center + {det_h}/2 - crop_bottom)\n"
        f"  cols [x_center - {det_w}/2 + crop_left, "
        f"x_center + {det_w}/2 - crop_right)\n"
        "\n"
        "columns: z_tile x_tile z_center x_center "
        "crop_top crop_bottom crop_left crop_right"
    )
    rows = np.array([
        [p["zi"], p["xi"],
         p["z_center"], p["x_center"],
         p["crop_top"], p["crop_bottom"], p["crop_left"], p["crop_right"]]
        for p in placements
    ], dtype=np.int64)
    np.savetxt(path, rows, fmt="%d", header=header)


def main() -> None:
    from mpi_utils import banner
    banner("0", "plan mosaic tile layout — schematic PNG + mosaic_positions.txt")
    sample_r_px = mm_to_px(SAMPLE_D_MM) / 2.0
    sample_h_px = mm_to_px(SAMPLE_H_MM)

    x_axis, origins, r_in, r_out = compute_x_layout(sample_r_px)
    z_positions, z_overshoot = compute_z_stack(sample_h_px)
    n_tiles = len(origins)
    n_z     = len(z_positions)
    virt_R  = r_out[-1]
    step_mm = px_to_mm(DET_W - OVERLAP)
    total_proj = NTHETA * n_tiles * n_z

    print("=== mosaic layout ===")
    print(f"pixel size      : {PIXEL_UM} µm")
    print(f"detector        : {DET_W} x {DET_H} px "
          f"({px_to_mm(DET_W):.3f} x {px_to_mm(DET_H):.3f} mm)")
    print(f"sample cylinder : ⌀{SAMPLE_D_MM:.3f} mm × {SAMPLE_H_MM:.3f} mm tall  "
          f"({SAMPLE_D_PX} × {SAMPLE_H_PX} voxels @ {VOXEL_UM} µm)")
    print(f"axis inset      : {AXIS_INSET} px = {px_to_mm(AXIS_INSET)*1e3:.1f} µm")
    print(f"x-overlap       : {OVERLAP} px = {px_to_mm(OVERLAP)*1e3:.1f} µm")
    print(f"x-shift step    : {DET_W - OVERLAP} px = {step_mm:.3f} mm")
    print(f"x tiles         : {n_tiles} (0 + {n_tiles-1} shifts)")
    print(f"x origins  (mm) : {[f'{px_to_mm(o):+.3f}' for o in origins]}")
    for i in range(n_tiles):
        print(f"  tile {i}: x=[{px_to_mm(origins[i]):+.3f}, "
              f"{px_to_mm(origins[i]+DET_W):+.3f}] mm  "
              f"virtual r=[{px_to_mm(r_in[i]):.3f}, "
              f"{px_to_mm(r_out[i]):.3f}] mm")
    print(f"virtual FOV     : diameter {px_to_mm(2*virt_R):.3f} mm "
          f"= {int(2*virt_R)} px "
          f"({'OK' if 2*virt_R >= 2*sample_r_px else 'INSUFFICIENT'})")
    # Reconstruction voxel = detector pixel (upsample_big.py runs UPS=1).
    # Reconstruct on the pipeline grid PIPELINE_N (24576 at UPS=8) rather
    # than on the exact virtual FOV: it contains the FOV and is FFT-friendly
    # (3072·UPS = 2^10·3·UPS), which 2·virt_R is not.
    # The grid must contain the SAMPLE; the tiles' virtual reach may exceed it
    # (at low UPS tile 0 alone already overshoots the small sample), and that
    # surplus is simply not reconstructed.
    rec_ratio = VOXEL_UM / PIXEL_UM
    rec_fov   = int(round(2 * virt_R / rec_ratio))     # tiles reach this far
    rec_req   = int(round(2 * sample_r_px / rec_ratio))  # must cover this
    rec_nx    = PIPELINE_N
    if rec_nx < rec_req:
        raise ValueError(f"pipeline grid {rec_nx} < sample ⌀ {rec_req} px")
    rec_nz = int(round(sample_h_px / rec_ratio))
    print(f"REC volume      : {rec_nx} x {rec_nx} x {rec_nz} voxels "
          f"@ {VOXEL_UM} µm  "
          f"(pipeline grid; sample ⌀{rec_req} px + "
          f"{(rec_nx - rec_req)//2} px pad each side; tiles reach {rec_fov} px"
          + (", clipped)" if rec_fov > rec_nx else ")"))
    print(f"                : {rec_nx*rec_nx*rec_nz:.3e} voxels "
          f"= {rec_nx*rec_nx*rec_nz*4/1e12:.2f} TB (float32)")
    print(f"z stacks        : {n_z} (step {px_to_mm(DET_H-Z_OVERLAP):.3f} mm, "
          f"uniform overlap {Z_OVERLAP} px)")
    print(f"z overshoot     : {z_overshoot:.1f} px = "
          f"{px_to_mm(z_overshoot)*1e3:.1f} µm (each end)")
    print(f"z origins  (mm) : {[f'{px_to_mm(z):+.3f}' for z in z_positions]}")
    print(f"angles          : {NTHETA} over {ANG_MAX}°")
    print(f"TOTAL PROJ.     : {NTHETA} × {n_tiles} × {n_z} = {total_proj}")
    scan_s = total_proj / FPS
    print(f"SCAN TIME       : {total_proj}/{FPS:.0f} fps = {scan_s:.0f} s "
          f"= {scan_s/3600:.2f} h  (frame time only, no motor/flat overhead)")
    print(f"RAW DATA        : {total_proj*DET_W*DET_H*2/1e12:.1f} TB (uint16)")

    # Outputs split by file type: positions text file lives in
    # mosaic_modeling/modeling/mosaic_positions/ (a single-purpose folder shared with
    # step4/step5), schematic PNG stays in mosaic_modeling/modeling/drawings/
    # alongside the other figure-generation scripts.  No
    # matter where the user launched python from — so drawing scripts
    # and their PNG/txt artifacts stay side by side.
    _SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    _DRAW_DIR   = os.path.join(_SCRIPT_DIR, "drawings")
    _POS_DIR    = os.path.join(_SCRIPT_DIR, "mosaic_positions")
    os.makedirs(_DRAW_DIR, exist_ok=True)
    os.makedirs(_POS_DIR,  exist_ok=True)
    positions_path = os.path.join(_POS_DIR, f"mosaic_positions{UPS}.txt")
    # Big-projection dims match step2/step3 (--in-nz/--in-n default 3072 · UPS).
    # z_pad = (NZ - SAMPLE_H_PX)/2 matches step4's derivation of the same offset.
    _NZ = _N = PIPELINE_N
    _z_pad = (_NZ - SAMPLE_H_PX) // 2
    placements = compute_tile_placements(_NZ, _N,
                                         det_h=DET_H, det_w=DET_W,
                                         z_pad=_z_pad,
                                         x_origins=origins,
                                         z_positions=z_positions)
    write_positions_file(positions_path, _NZ, _N, DET_H, DET_W,
                         n_z, n_tiles, ntheta=NTHETA, overlap=OVERLAP,
                         placements=placements)

    # ============ figure ============
    plt.rcParams.update({"font.size": 2 * 10.0})   # 2x the matplotlib default
    fig, (axL, axM, axR) = plt.subplots(1, 3, figsize=(34, 14.0),
                                         gridspec_kw={"width_ratios": [1.3, 0.55, 1.0]})

    tile_colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple",
                   "tab:brown", "tab:pink", "tab:olive", "tab:cyan"][:n_tiles]

    # --------- LEFT: full physical view (mm) ----------
    axL.set_aspect("equal")
    # Include mirror tiles (reflected about x=0) in the frame.
    _mirror_lo_mm = -px_to_mm(origins[-1] + DET_W)
    x_lo_mm = min(-SAMPLE_D_MM / 2, _mirror_lo_mm) - 3.0
    x_hi_mm = px_to_mm(origins[-1] + DET_W) + 3.0
    y_lim   = SAMPLE_D_MM / 2 + 4.0
    axL.set_xlim(x_lo_mm, x_hi_mm)
    axL.set_ylim(y_lim, -y_lim)
    axL.set_xlabel("x [mm]  (relative to rotation axis)")
    axL.set_ylabel("y [mm]")
    header_txt = (
        f"360° extended-FOV mosaic — {n_tiles} x-tiles × {n_z} z-stacks × {NTHETA} angles\n"
        f"detector {DET_W}×{DET_H} px @ {PIXEL_UM} µm  |  "
        f"voxel = det.pixel = {VOXEL_UM} µm  |  "
        f"overlap {OVERLAP} px = {px_to_mm(OVERLAP)*1e3:.0f} µm\n"
        f"solid = direct placement (angles [0°,180°));  "
        f"dashed = mirror placement (angles [180°,360°) via h-flip)")
    axL.set_title("physical view — x–y slice at mid-z")

    # Full sample cross-section (cylinder → circle in xy plane)
    axL.add_patch(Circle((0, 0), SAMPLE_D_MM / 2,
                         facecolor="tab:red", alpha=0.08,
                         edgecolor="tab:red", lw=1.8))
    axL.text(0, SAMPLE_D_MM / 2 + 0.4,
             f"sample cylinder ⌀{SAMPLE_D_MM:.2f} mm",
             ha="center", color="tab:red", fontsize=20)

    # Detector tiles at mid-z, drawn as thin horizontal bars because
    # DET_H (3.4 mm) is much smaller than sample height/diameter.
    # Solid = direct placement (angles [0°, 180°)); dashed = mirror
    # placement used by step5 for angles [180°, 360°) via the parallel-
    # beam identity proj(θ, x) = proj(θ+π, N-1-x).
    y_tile_mm = -px_to_mm(DET_H) / 2
    tile_h_mm = px_to_mm(DET_H)
    w_mm      = px_to_mm(DET_W)
    for i, (x0, col) in enumerate(zip(origins, tile_colors)):
        x0_mm = px_to_mm(x0)
        # Direct placement (solid, filled).
        axL.add_patch(Rectangle((x0_mm, y_tile_mm), w_mm, tile_h_mm,
                                facecolor=col, alpha=0.35,
                                edgecolor=col, lw=1.4))
        axL.text(x0_mm + w_mm / 2, y_tile_mm + tile_h_mm / 2, f"{i}",
                 ha="center", va="center", fontsize=32, color=col,
                 fontweight="bold")
        # Mirror placement (dashed outline, no fill) at the reflection
        # of the direct footprint across the rotation axis.
        mx0_mm = -x0_mm - w_mm
        axL.add_patch(Rectangle((mx0_mm, y_tile_mm), w_mm, tile_h_mm,
                                facecolor="none",
                                edgecolor=col, lw=1.2, linestyle="--"))
        axL.text(mx0_mm + w_mm / 2, y_tile_mm + tile_h_mm / 2, f"{i}'",
                 ha="center", va="center", fontsize=26, color=col,
                 fontweight="bold", alpha=0.85)

    # Overlap bands (physical x-overlap) — direct side only; the mirror
    # side mirrors these bands and is left visually implicit.
    for i in range(n_tiles - 1):
        x_b = px_to_mm(origins[i + 1])
        band_w = px_to_mm(origins[i] + DET_W) - x_b
        axL.add_patch(Rectangle((x_b, y_tile_mm), band_w, tile_h_mm,
                                facecolor="0.15", alpha=0.55, edgecolor="none"))

    # Rotation axis
    axL.axvline(0, color="black", lw=1.5)
    axL.plot(0, 0, "+", color="black", ms=16, mew=2.4)

    # Axis-inset annotation
    axL.annotate(
        f"rot. axis is {AXIS_INSET} px = {px_to_mm(AXIS_INSET)*1e3:.0f} µm\n"
        f"inside tile 0's left border",
        xy=(0, y_tile_mm),
        xytext=(-SAMPLE_D_MM / 2 + 2, y_tile_mm - 4),
        ha="left", fontsize=18,
        arrowprops=dict(arrowstyle="->", color="0.3", lw=1))

    # x-shift arrows: one per shift, labelled in mm, positioned BELOW tiles
    y_arrow = y_tile_mm + tile_h_mm + 1.6
    for i in range(n_tiles - 1):
        x_from = px_to_mm(origins[i]) + px_to_mm(DET_W) / 2
        x_to   = px_to_mm(origins[i+1]) + px_to_mm(DET_W) / 2
        axL.annotate("", xy=(x_to, y_arrow), xytext=(x_from, y_arrow),
                     arrowprops=dict(arrowstyle="->", color="0.25", lw=1.2))
        if i == n_tiles // 2 - 1:      # label the uniform step once
            axL.text((x_from + x_to) / 2, y_arrow + 0.5,
                     f"x-step {step_mm:.2f} mm", ha="center", va="top",
                     color="0.25", fontsize=18)

    # Tile-origin ticks in mm above the tiles
    for x0 in origins:
        x0_mm = px_to_mm(x0)
        axL.plot([x0_mm, x0_mm], [y_tile_mm - 0.15, y_tile_mm - 0.6],
                 color="0.4", lw=0.8)
        axL.text(x0_mm, y_tile_mm - 0.7, f"{x0_mm:+.2f}",
                 ha="center", va="bottom", fontsize=18, color="0.35")

    # Virtual FOV bracket
    y_br = -y_lim + 1.0
    axL.annotate("", xy=(px_to_mm(virt_R), y_br),
                 xytext=(px_to_mm(-virt_R), y_br),
                 arrowprops=dict(arrowstyle="<->", color="tab:red", lw=1.6))
    axL.text(0, y_br + 0.6,
             f"virtual FOV via 360° = {px_to_mm(2*virt_R):.2f} mm",
             ha="center", color="tab:red", fontsize=20)

    # --------- MIDDLE: vertical z-scan (side view, mm) ----------
    axM.set_aspect("equal")
    det_w_mm = px_to_mm(DET_W)
    det_h_mm = px_to_mm(DET_H)
    z_step_mm = px_to_mm(DET_H - Z_OVERLAP)
    overshoot_mm = px_to_mm(z_overshoot)
    z_x_lo = -SAMPLE_D_MM / 2 - 1.0
    z_x_hi =  SAMPLE_D_MM / 2 + 5.5  # room for shift arrows/labels on the right
    z_z_lo = -overshoot_mm - 2.5
    z_z_hi =  SAMPLE_H_MM + overshoot_mm + 2.5
    axM.set_xlim(z_x_lo, z_x_hi)
    axM.set_ylim(z_z_hi, z_z_lo)                 # z-axis increasing downward
    axM.set_xlabel("x [mm]")
    axM.set_ylabel("z [mm]  (vertical)")
    axM.set_title(
        f"z-mosaic (side view) — {n_z} z-positions\n"
        f"detector {det_h_mm:.2f} mm tall, z-overlap {Z_OVERLAP} px "
        f"= {px_to_mm(Z_OVERLAP)*1e3:.0f} µm\n"
        f"overshoot ±{overshoot_mm*1e3:.0f} µm at z0 / z{n_z-1}"
    )

    # Sample cylinder projected on xz plane (rectangle SAMPLE_D_MM × SAMPLE_H_MM)
    axM.add_patch(Rectangle((-SAMPLE_D_MM / 2, 0),
                             SAMPLE_D_MM, SAMPLE_H_MM,
                             facecolor="tab:red", alpha=0.08,
                             edgecolor="tab:red", lw=1.6))
    axM.text(0, -0.6, f"sample cylinder ⌀{SAMPLE_D_MM:.2f} × {SAMPLE_H_MM:.2f} mm",
             ha="center", color="tab:red", fontsize=18)

    # Rotation axis
    axM.axvline(0, color="black", lw=1.2)

    # 10 z-stack detector rectangles at x = tile 0 position
    x0_mm = px_to_mm(origins[0])
    zcolors = plt.cm.viridis(np.linspace(0.05, 0.9, n_z))
    for i, z0 in enumerate(z_positions):
        z0_mm = px_to_mm(z0)
        axM.add_patch(Rectangle((x0_mm, z0_mm), det_w_mm, det_h_mm,
                                facecolor=zcolors[i], alpha=0.55,
                                edgecolor=zcolors[i], lw=1.0))
        axM.text(x0_mm + det_w_mm / 2, z0_mm + det_h_mm / 2, f"z{i}",
                 ha="center", va="center", fontsize=18, color="white",
                 fontweight="bold")

    # z-overlap bands
    for i in range(n_z - 1):
        z_b = px_to_mm(z_positions[i + 1])
        band_h = px_to_mm(z_positions[i] + DET_H) - z_b
        axM.add_patch(Rectangle((x0_mm, z_b), det_w_mm, band_h,
                                facecolor="0.1", alpha=0.5, edgecolor="none"))

    # z-shift arrows on the right, labeled in mm
    x_arrow = x0_mm + det_w_mm + 0.8
    for i in range(n_z - 1):
        z_from = px_to_mm(z_positions[i] + DET_H / 2)
        z_to   = px_to_mm(z_positions[i + 1] + DET_H / 2)
        axM.annotate("", xy=(x_arrow, z_to), xytext=(x_arrow, z_from),
                     arrowprops=dict(arrowstyle="->", color="0.3", lw=1.0))
    # single mm label (uniform step, except last which is clamped).  With a
    # 3072-px detector the UPS=1 sample fits one z-position, so there is no
    # shift to label -- and no z_positions[1] to place it between.
    if n_z > 1:
        axM.text(x_arrow + 0.3,
                 (px_to_mm(z_positions[0] + DET_H / 2) +
                  px_to_mm(z_positions[1] + DET_H / 2)) / 2,
                 f"z-shift {z_step_mm:.2f} mm\n({DET_H - Z_OVERLAP} px)",
                 ha="left", va="center", color="0.3", fontsize=18)

    # Note about x-mosaic repetition per z
    axM.text(z_x_lo + 0.3, z_z_hi - 0.5,
             f"× {n_tiles} x-tiles\nper z-position",
             ha="left", va="bottom", color="0.35", fontsize=18,
             bbox=dict(boxstyle="round", facecolor="white",
                       edgecolor="0.7", pad=0.3))

    # --------- RIGHT: virtual radial coverage (mm) ----------
    axR.set_aspect("equal")
    lim_mm = px_to_mm(virt_R) * 1.15
    axR.set_xlim(-lim_mm, lim_mm)
    axR.set_ylim(-lim_mm, lim_mm)
    axR.set_xlabel("x - x_axis [mm]")
    axR.set_ylabel("y - y_axis [mm]")
    axR.set_title("Virtual sample coverage (top-down, 360° scan)\n"
                  "tile 0 → central disk, tiles 1..N → concentric annuli")

    for i, (ri, ro, col) in enumerate(zip(r_in, r_out, tile_colors)):
        w = Wedge((0, 0), px_to_mm(ro), 0, 360,
                  width=px_to_mm(ro - ri),
                  facecolor=col, alpha=0.30, edgecolor=col, lw=1.0)
        axR.add_patch(w)
        r_mid = px_to_mm((ri + ro) / 2)
        axR.text(r_mid, 0.4, f"{i}", ha="center", va="bottom",
                 color=col, fontsize=26, fontweight="bold")

    # Sample cylinder cross-section
    axR.add_patch(Circle((0, 0), SAMPLE_D_MM / 2,
                         fill=False, edgecolor="tab:red", lw=2.0))
    axR.text(0, SAMPLE_D_MM / 2 + 0.5, f"sample ⌀{SAMPLE_D_MM:.2f} mm",
             ha="center", color="tab:red")

    # Angle spokes (capped at MAX_DRAWN_SPOKES so the figure stays legible
    # when NTHETA is in the thousands).
    n_drawn = min(NTHETA, MAX_DRAWN_SPOKES)
    thetas  = np.linspace(0, np.pi * ANG_MAX / 180, n_drawn, endpoint=False)
    for th in thetas:
        axR.plot([0, px_to_mm(virt_R) * np.cos(th)],
                 [0, px_to_mm(virt_R) * np.sin(th)],
                 color="0.4", lw=0.4, alpha=0.6)

    # 360° arc arrow
    arc_r = px_to_mm(virt_R) * 1.05
    arc_th = np.linspace(np.deg2rad(15), np.deg2rad(345), 200)
    axR.plot(arc_r * np.cos(arc_th), arc_r * np.sin(arc_th),
             color="black", lw=1.0)
    axR.add_patch(FancyArrowPatch(
        (arc_r * np.cos(np.deg2rad(345)), arc_r * np.sin(np.deg2rad(345))),
        (arc_r * np.cos(np.deg2rad(348)), arc_r * np.sin(np.deg2rad(348))),
        arrowstyle="->", mutation_scale=16, color="black"))
    axR.text(0, arc_r + 0.5,
             f"{ANG_MAX}° / {NTHETA} angles"
             + (f" ({n_drawn} drawn)" if n_drawn < NTHETA else ""),
             ha="center", fontsize=20)

    axR.plot(0, 0, "+", color="black", ms=16, mew=2.4)

    # Parameter box
    txt = (f"pixel = voxel: {PIXEL_UM} µm\n"
           f"detector     : {DET_W}x{DET_H} px\n"
           f"             = {px_to_mm(DET_W):.2f}x{px_to_mm(DET_H):.2f} mm\n"
           f"sample       : ⌀{SAMPLE_D_MM:.2f} × {SAMPLE_H_MM:.2f} mm cyl.\n"
           f"x-overlap    : {OVERLAP} px ({px_to_mm(OVERLAP)*1e3:.0f} µm)\n"
           f"x-shift step : {step_mm:.2f} mm ({DET_W-OVERLAP} px)\n"
           f"axis inset   : {AXIS_INSET} px\n"
           f"x tiles      : {n_tiles} (0 + {n_tiles-1} shifts)\n"
           f"z stacks     : {n_z} "
           f"(step {px_to_mm(DET_H-Z_OVERLAP):.2f} mm)\n"
           f"z overshoot  : ±{overshoot_mm*1e3:.0f} µm\n"
           f"angles       : {NTHETA} × {ANG_MAX}°\n"
           f"virtual FOV  : {px_to_mm(2*virt_R):.2f} mm\n"
           f"recon volume : {rec_nx}×{rec_nx}×{rec_nz} vx @ {VOXEL_UM} µm\n"
           f"             = {rec_nx*rec_nx*rec_nz*4/1e12:.2f} TB f32\n"
           f"total proj.  : {NTHETA}×{n_tiles}×{n_z} = {total_proj}\n"
           f"scan time    : {total_proj/FPS/3600:.2f} h @ {FPS:.0f} fps")
    axR.text(-lim_mm * 0.98, -lim_mm * 0.98, txt, family="monospace",
             fontsize=18, va="bottom", ha="left",
             bbox=dict(boxstyle="round", facecolor="white",
                       edgecolor="0.7", pad=0.4))

    plt.tight_layout(rect=[0, 0, 1, 0.915])
    fig.canvas.draw()
    _r = fig.canvas.get_renderer()
    _top = max(a.get_tightbbox(_r).y1 for a in (axL, axM, axR))
    fig.suptitle(header_txt, va="bottom",
                 y=_top / fig.bbox.height + 0.006)
    out_png = os.path.join(_DRAW_DIR, f"mosaic_schematic{UPS}.png")
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"saved {out_png}")
    print(f"saved {positions_path}")


if __name__ == "__main__":
    main()
