"""Acquisition geometry and processing parameters of the Berea sandstone scans
(APS 19-BM, Nov 2026).  All positions are in unbinned detector pixels; use
geometry(series, binning) to get them for the binned raw files."""

PIXEL = 1.889e-6          # m, unbinned
ENERGY = 70.0             # keV (Paganin; beam > 70 keV, Ge filter)
DISTANCE = 0.6            # m, sample-detector
ALPHA = 1e-4              # Paganin regularisation
THETA = (0.0, 359.9118)   # deg, linspace over the 18001 projections

# scan number: (row, column) of each scan in the stitched frame
SERIES = {
    "full": dict(
        prefix="big_sandstone_full_",
        tiles={82: (0, 0), 83: (0, 3176), 84: (2118, 0), 85: (2118, 3176),
               86: (4235, 0), 87: (4235, 3176), 88: (6352, 0), 89: (6352, 3176),
               90: (8469, 0), 91: (8469, 3176), 92: (10587, 0), 93: (10587, 3176),
               94: (12704, 0), 95: (12704, 3176), 96: (14821, 0), 97: (14821, 3176),
               98: (16939, 0), 99: (16939, 3176), 100: (19056, 0), 101: (19056, 3176),
               102: (21173, 0), 103: (21173, 3176)},
        center=944.0),       # rotation axis, tomocupy convention, wide frame
    "full2": dict(
        prefix="big_sandstone_full2_",
        tiles={104: (0, 0), 105: (0, 3176), 106: (2117, 0), 107: (2117, 3176),
               108: (4234, 0), 109: (4234, 3176), 110: (6351, 0), 111: (6351, 3176),
               112: (8468, 0), 113: (8468, 3176), 114: (10586, 0), 115: (10586, 3176),
               116: (12703, 0), 117: (12703, 3176), 118: (14820, 0), 119: (14820, 3176),
               120: (16938, 0), 121: (16938, 3176)},
        center=943.0),
}
INNER_BRIGHT, OUTER_BRIGHT = 0.617, 1.0   # flat / projection exposure per column

# stitching / ring removal
MARGIN = 64               # tile edge rows/columns left out of the blend
DEZINGER = 5              # median width (angles, columns)
DEZINGER_THRESHOLD = 5000
FW = dict(sigma=1.0, wname="sym16", level=7)   # tomocupy remove_stripe_fw

# full2 relative to full in the reconstruction frame (unbinned voxels):
# full2[z, y, x] ~ full[z + DZ, y + DY, x + DX]; measured by join.py register
JOIN_SHIFT = (21173, -2, -266)
JOIN_BLEND = (400, 1400)  # blend band, slices after DZ (unbinned)


def geometry(series, b=1):
    """tiles {scan: (row, col)}, bright ratio per scan, center, margin, pixel
    for raw data binned b x b"""
    s = SERIES[series]
    tiles = {k: (r // b, c // b) for k, (r, c) in s["tiles"].items()}
    bright = {k: (INNER_BRIGHT if c == 0 else OUTER_BRIGHT) for k, (_, c) in s["tiles"].items()}
    return dict(prefix=s["prefix"], tiles=tiles, bright=bright,
                center=s["center"] / b, margin=max(MARGIN // b, 4), pixel=PIXEL * b)
