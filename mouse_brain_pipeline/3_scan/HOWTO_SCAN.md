# How to run the high-res scan at 19-BM (TomoScan + `mosaic_scan_mouse2.py`)

The script does not replace TomoScan: it sets the TomoScan PVs for each segment and presses StartScan, then checks the file.
Everything not listed under "set by the script" must be right in the TomoScan GUI **before** you start.

## 0. Prepare (once per sample / distance)
1. Mount the sample, set the detector distance (sample - detector) for the experiment and write it down: it is needed for Paganin later (not stored in the raw files as a propagation distance; the files only hold the detector z, e.g. 550 mm and 800 mm for our 0.25 m and 0.50 m).
2. Detector (Orca): exposure and gain as chosen (the script sets the exposure of the projections, default 0.03 s, `--exposure`); flats use their own exposure (`FlatExposureTime`, we used 0.010 s) - set it in the GUI.
3. TomoScan GUI checks (screenshot them in the logbook):
   - scan type = fly scan, `NumFlatFields` (we use 20) and `NumDarkFields` (we use 10) set; the flat position (sample moved out of the beam: `SampleOutX` / `SampleOutY`) is a place with no sample in the whole field of view. The script sets `SampleOutY` equal to the scan Y, so make sure `SampleOutX` really moves the sample out.
   - HDF5 file plugin `19bmOrca:HDF1:` enabled, path = the data folder, auto-increment on; the script resets the file number to 1 at the start of each segment.
   - `19bm:TomoScan:SampleName` is set by the script (`--base`, default `mouse_brain2_hr`), `FileName` too: files are `data/<base>_L<LL>_r<r>_s<seg>_<id>.h5`.
   - beam permit PV `S19BM-PSS:FES:FEEPSPermitM` (value 1 = beam ok) is the one the script waits on; change `BEAM_PV` in the script for another beamline.
4. Rotation: the script gives start angle, step and `NumAngles` of every segment; the step is a whole number of encoder counts (8,192,000 per turn), which is why 180 deg is always on the grid. Nothing to set by hand; do **not** change the rotation speed limits during the run.
5. Plan: `plan_rescan_32000.csv` (or the plan you made in `2_sparse_angles`). One plan for the whole scan.
6. Test the beam check on an existing file: `python check_beam.py some_file.h5` (prints frames, median signal, lost ranges).

## 1. What the script sets for every segment (do not set by hand)
`SampleName`, `FileName`, `SampleInX` (ring), `SampleInY` and `SampleOutY` (level), `ExposureTime`, `DarkFieldMode` (Start only in the first plan row), `FlatFieldMode` (Start only at segment 1 of a tile),
`ReturnRotation` (Yes only on the last segment of a tile), `RotationStart`, `RotationStep`, `NumAngles`, then `StartScan`. At exit it restores `DarkFieldMode`, `FlatFieldMode`, `ReturnRotation`.

## 2. Dry run, then go (on the beamline computer, in the folder with the plan)
```
cd <scan folder>                      # contains mosaic_scan_mouse2.py, check_beam.py, the plan
python mosaic_scan_mouse2.py plan_rescan_32000.csv --dry-run 1 6    # prints the caputs of tiles 1..6; check positions, angles, flats/darks
python mosaic_scan_mouse2.py plan_rescan_32000.csv                  # the real run (leave it running; each segment is checked)
```
- If the beamline computer cannot read the data folder, add `--check-cmd "ssh HOST /path/to/python /path/to/check_beam.py"` (and `--path-map` if the mount point differs).
- Stop: Ctrl-C **between** segments (during a segment wait for it to finish, or stop TomoScan in the GUI and redo the segment).
- Resume at a given tile/segment (e.g. after a stop or a crash): `--at LEVEL RING [SEG]`; redo exactly one segment: `--at LEVEL RING SEG --only`.
- The script stops by itself if the beam check cannot run, or if a segment fails 3 times (beam loss or too few frames).

## 3. While it runs
- `python ../monitor/monitor_scan.py plan.csv . scan.png` shows tile status, the beam signal of every file and the ETA.
- Files written next to the script: `scan_log.csv` (every attempt), `beam_check.csv`, `good_files.txt`, `progress.json`.
- Frame rate / duration: ~42 s per tile + ~15-60 s per extra segment at 0.03 s exposure; our 91 segments (1.2 M angles) took about 11 h.
- A repeated segment is written under the same name (`_001`) or with the next id (`_002`); processing always uses the newest file.

## 4. After the scan
- Compare `scan_log.csv` with the plan: every segment must appear with result OK. A segment that ran but was not logged (e.g. started before logging) shows up as "partial" in the monitor figure: check its file size = n_angles x frame bytes (2368 x 4432 x 2 B = 21 MB).
- Copy the data to the computing site (we saw ~700 MB/s to Polaris) and start the tile processing while the scan is still running: `5_processing`.
