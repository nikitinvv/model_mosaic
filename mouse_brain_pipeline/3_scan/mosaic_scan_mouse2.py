"""High-resolution mosaic scan of the mouse brain, repeat at a longer propagation distance (sample mouse_brain2_hr) at 19-BM.

Plays plan_rescan.csv (made by make_rescan_plan.py): one row per angle SEGMENT.  A tile (level, ring) has one segment
if it is dense all round (or a pure filler), several when it has dense windows (brain in view of the ring's strip, step
400 counts) and sparse windows (1 in 10 angles, step 4000 counts).  Every segment is its own fly scan, like
mosaic_scan_19bm.py for the marmoset, written to its own file:
    data/mouse_brain2_hr_L<level>_r<ring>_s<segment>_<id>.h5     (<id> = HDF plugin file number)
Order: levels with increasing Y, on every level the OUTER ring first (r3, r2, r1), segments in angle order.
Flats only at segment 1 of every tile, darks only at the very first segment of the plan.
ReturnRotation is 'No' for every segment except the LAST segment of a tile ('Yes'); the original value is restored at exit.
The beam-loss check (check_beam.py) runs after EVERY segment file; a lost beam means that segment is scanned again
(up to --max-retries times, waiting for the beam first).

plan_rescan.csv columns: scan,level,ring,sample_x_mm,sample_y_mm,segment,kind,start_deg,n_angles,step_deg,end_deg,
                         start_count,step_count,end_count,note
The rotation step is step_count * 360 / cpr (integer encoder counts, 8192000 per turn); start_count is on the
4000-count grid, so 180 deg is always hit.

Usage (on the beamline computer, in this folder):
    python mosaic_scan_mouse2.py plan_rescan.csv --dry-run          # print the caputs, move nothing
    python mosaic_scan_mouse2.py plan_rescan.csv                    # whole plan
    python mosaic_scan_mouse2.py plan_rescan.csv 7 20               # scan numbers (tiles) 7..20
    python mosaic_scan_mouse2.py plan_rescan.csv --at 5 2           # start at level 5 ring 2 (segment 1), continue
    python mosaic_scan_mouse2.py plan_rescan.csv --at 5 2 3         # start at level 5 ring 2 segment 3, continue
    python mosaic_scan_mouse2.py plan_rescan.csv --at 5 2 --only    # only that tile (all its segments)
    python mosaic_scan_mouse2.py plan_rescan.csv --at 5 2 3 --only  # only that segment
    python mosaic_scan_mouse2.py plan_rescan.csv --simulate-beamloss 3 --dry-run   # test the repeat logic (row 3)

Options:
    --exposure S         frame exposure, s (default 0.03)
    --cpr N              encoder counts per 360 deg (default 8192000)
    --base NAME          sample / file base name (default mouse_brain2_hr); FileName = data/NAME_L<level>_r<ring>_s<segment>
    --darks MODE         auto (default: darks only in the first row of the plan) | first (first row of this run) | all | none
    --flats MODE         auto (default: flats at segment 1 of every tile) | all (before every segment) | none
    --no-beam-check      do not check the files
    --check-cmd CMD      how to run check_beam.py when this machine cannot read the data folder, e.g.
                         "ssh tomo4 /home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python /home/beams2/VNIKITIN/mosaic_modeling/datasets/mouse/hr_plan/check_beam.py"
                         (default: this python with check_beam.py next to this script)
    --path-map FROM TO   replace FROM by TO in the data file path before checking (the data folder as this machine sees it)
    --check-thresh F     frames below F x median signal count as lost (default 0.5)
    --max-retries N      repeats of one segment after beam loss (default 3); after that the run stops
    --beam-settle S      seconds to wait after the beam is back before a repeat (default 60)
    --dry-run            print instead of caput

Files written next to this script: scan_log.csv (every attempt and its check), good_files.txt (the accepted file of every
segment), progress.json.  A repeated segment creates a NEW file (the HDF plugin counter goes on); the bad file stays on disk:
use good_files.txt to pick the right one.  Flat/dark modes are snapshotted at start-up and restored at exit.
"""
import csv
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DRY = False                                               # set by run(): a dry run writes no files
TOMO = '19bm:TomoScan:'
BEAM_PV, BEAM_OK = 'S19BM-PSS:FES:FEEPSPermitM', 1        # BeamReadyPVName / Value in the scan config


def parse(argv):
    o = dict(dry=False, exposure=0.03, cpr=8192000, base='mouse_brain2_hr', darks='auto', flats='auto', check=True,
             check_cmd=None, path_map=None, thresh=0.5, retries=3, settle=60.0, start=1, end=None, at=None, only=False, simulate=set(), csv=None)
    pos, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a == '--dry-run': o['dry'] = True
        elif a == '--no-beam-check': o['check'] = False
        elif a == '--only': o['only'] = True
        elif a == '--at':
            o['at'] = [int(argv[i + 1]), int(argv[i + 2]), 1]; o['at_seg'] = False; i += 2
            if i + 1 < len(argv) and argv[i + 1].isdigit(): o['at'][2] = int(argv[i + 1]); o['at_seg'] = True; i += 1
        elif a in ('--exposure', '--check-thresh', '--beam-settle'):
            i += 1; o[{'--exposure': 'exposure', '--check-thresh': 'thresh', '--beam-settle': 'settle'}[a]] = float(argv[i])
        elif a in ('--cpr', '--max-retries'):
            i += 1; o['cpr' if a == '--cpr' else 'retries'] = int(argv[i])
        elif a in ('--base', '--check-cmd'):
            i += 1; o['base' if a == '--base' else 'check_cmd'] = argv[i]
        elif a in ('--darks', '--flats'):
            i += 1
            if argv[i] not in ('auto', 'first', 'all', 'none') or (a == '--flats' and argv[i] == 'first'):
                raise SystemExit('bad value for ' + a)
            o[a[2:]] = argv[i]
        elif a == '--path-map': o['path_map'] = (argv[i + 1], argv[i + 2]); i += 2
        elif a == '--simulate-beamloss':
            i += 1; o['simulate'].add(int(argv[i]))
        elif a.startswith('--'): raise SystemExit('unknown option ' + a)
        else: pos.append(a)
        i += 1
    if not pos: raise SystemExit(__doc__)
    o['csv'] = pos[0]
    if len(pos) > 1: o['start'] = int(pos[1])
    if len(pos) > 2: o['end'] = int(pos[2])
    if o['only'] and o['at'] is None: raise SystemExit('--only needs --at LEVEL RING [SEGMENT]')
    return o


def load(path):
    with open(path) as f:
        return [dict(no=int(r['scan']), level=int(r['level']), ring=int(r['ring']), sx=float(r['sample_x_mm']), sy=float(r['sample_y_mm']),
                     seg=int(r['segment']), kind=r['kind'], n=int(r['n_angles']), step=int(r['step_count']), start=int(r['start_count']))
                for r in csv.DictReader(f)]


class IO:
    """caput / caget that only print in a dry run."""
    def __init__(self, dry):
        self.dry = dry
        self.epics = None if dry else __import__('epics')

    def put(self, pv, val, wait=True, timeout=60):
        if self.dry: print('  caput %s %r' % (pv, val))
        else: self.epics.caput(pv, val, wait=wait, timeout=timeout)

    def get(self, pv, default=None, string=False):
        if self.dry: return default
        v = self.epics.caget(pv, as_string=string)
        return default if v is None else v


def wait_for_beam(io):
    t0, last = time.time(), 0
    while io.get(BEAM_PV, BEAM_OK) != BEAM_OK:
        if time.time() - last > 60:
            print('    waiting for beam (%s) ... %.0f min' % (BEAM_PV, (time.time() - t0) / 60)); last = time.time()
        time.sleep(10)


def check_file(o, path, tag):
    """check_beam.py on a finished file -> dict(ok, bad_frames, ranges, error)."""
    if not o['check'] or o['dry'] or not path:
        return dict(ok=True, skipped=True)
    if o['path_map']: path = path.replace(o['path_map'][0], o['path_map'][1], 1)     # data folder as seen by the machine that checks
    base = o['check_cmd'] or '%s %s' % (shlex.quote(sys.executable), shlex.quote(os.path.join(HERE, 'check_beam.py')))
    if o['check_cmd'] and o['check_cmd'].startswith('ssh '):
        parts = o['check_cmd'].split(None, 2)
        if len(parts) == 3: base = 'ssh -o BatchMode=yes %s HDF5_USE_FILE_LOCKING=FALSE %s' % (parts[1], parts[2])
    log = '' if base.startswith('ssh ') else ' --log %s' % shlex.quote(os.path.join(HERE, 'beam_check.csv'))     # scan_log.csv has the results anyway
    cmd = '%s %s --thresh %g --tag %s%s --json' % (base, shlex.quote(path), o['thresh'], shlex.quote(tag), log)
    env = dict(os.environ, HDF5_USE_FILE_LOCKING='FALSE')
    r = dict(ok=False, error='not run')
    for attempt in range(4):                       # the file may still be closing when the scan returns
        if attempt: time.sleep(20)
        try:
            out = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=900, env=env).stdout.strip().splitlines()
            r = json.loads(out[-1]) if out else dict(ok=False, error='no output')
        except Exception as e:
            r = dict(ok=False, error=str(e))
        if not r.get('error'): break
    return r


def append_file(name, write):
    """Append to a bookkeeping file next to this script; never let a file problem stop a scan; nothing in a dry run."""
    if DRY: return
    p = os.path.join(HERE, name)
    try:
        new = not os.path.exists(p)
        with open(p, 'a', newline='') as f: write(f, new)
    except OSError as e:
        print('    [%s not updated: %s]' % (name, e))


def log_row(row):
    def w(f, new):
        c = csv.writer(f)
        if new: c.writerow(['time', 'tile', 'level', 'ring', 'segment', 'attempt', 'file', 'result', 'bad_frames', 'lost_ranges_deg', 'seconds'])
        c.writerow(row)
    append_file('scan_log.csv', w)


def fmt(s): s = int(max(0, s)); return '%d:%02d:%02d' % (s // 3600, s % 3600 // 60, s % 60)


def run(o):
    global DRY
    DRY = o['dry']
    scans = load(o['csv'])
    if not DRY:                                    # dry-run leftovers would be mixed into the real bookkeeping
        for name in ('good_files.txt', 'scan_log.csv'):
            p = os.path.join(HERE, name)
            if os.path.exists(p) and '/dry/run/' in open(p).read():
                raise SystemExit('%s contains dry-run entries (/dry/run/...). Remove the dry-run leftovers first:\n    rm %s %s %s'
                                 % (p, os.path.join(HERE, 'good_files.txt'), os.path.join(HERE, 'scan_log.csv'), os.path.join(HERE, 'progress.json')))
    io = IO(o['dry'])
    for k, sc in enumerate(scans): sc['row'] = k + 1                      # global row number (first row of the plan = 1)
    first_row = 0
    last_seg = {}                                                          # last segment of every tile: only that one returns the rotation to its start
    for sc in scans: last_seg[(sc['level'], sc['ring'])] = max(last_seg.get((sc['level'], sc['ring']), 0), sc['seg'])
    if o['at']:
        L, R, S = o['at']
        m = [k for k, sc in enumerate(scans) if (sc['level'], sc['ring'], sc['seg']) == (L, R, S)]
        if not m: raise SystemExit('no level %d ring %d segment %d in the plan' % (L, R, S))
        first_row = m[0]
        o['start'] = scans[first_row]['no']
        if o['only']: o['end'] = scans[first_row]['no']
    end = o['end'] if o['end'] is not None else scans[-1]['no']
    todo = [sc for k, sc in enumerate(scans) if k >= first_row and o['start'] <= sc['no'] <= end]
    if o['at'] and o['only'] and o['at_seg']: todo = todo[:1]
    print('# %d segments (tiles %d..%d of %d), exposure %.3f s, sample %s%s' % (len(todo), o['start'], end, scans[-1]['no'], o['exposure'], o['base'], '  [DRY RUN]' if o['dry'] else ''))
    orig_ret = io.get(TOMO + 'ReturnRotation', 'Yes', string=True)
    orig_dark = io.get(TOMO + 'DarkFieldMode', 'Start', string=True); orig_flat = io.get(TOMO + 'FlatFieldMode', 'Start', string=True)
    fp = io.get(TOMO + 'FilePluginPVPrefix', '19bmOrca:HDF1:', string=True)
    name_pv, num_pv = (fp + 'FullFileName_RBV', fp + 'FileNumber') if fp else (None, None)
    try: io.put(TOMO + 'SampleName', o['base'])
    except Exception as e: print('# SampleName not set (%s)' % e)
    t_run, per, done, repeats = time.time(), [], [], 0
    try:
        for k, sc in enumerate(todo):
            fname = 'data/%s_L%02d_r%d_s%d' % (o['base'], sc['level'], sc['ring'], sc['seg'])      # always under data/; the plugin adds _<id>
            step_deg = sc['step'] * 360.0 / o['cpr']
            print('[%d/%d] tile %d  L%d r%d s%d (%s)  X=%.3f  Y=%.3f  %d angles x %.6f deg from %.4f deg' %
                  (k + 1, len(todo), sc['no'], sc['level'], sc['ring'], sc['seg'], sc['kind'], sc['sx'], sc['sy'], sc['n'], step_deg, sc['start'] * 360.0 / o['cpr']))
            for attempt in range(1, o['retries'] + 2):
                wait_for_beam(io)
                if attempt > 1 and o['settle']:
                    print('    repeat %d: settling %.0f s' % (attempt - 1, o['settle']))
                    if not o['dry']: time.sleep(o['settle'])
                io.put(TOMO + 'FileName', fname)
                if attempt == 1 and num_pv: io.put(num_pv, 1)             # repeats keep counting: new file, nothing overwritten
                io.put(TOMO + 'SampleInY', sc['sy']); io.put(TOMO + 'SampleOutY', sc['sy']); io.put(TOMO + 'SampleInX', sc['sx'])
                io.put(TOMO + 'ExposureTime', o['exposure'])
                dark = (o['darks'] == 'all') or (o['darks'] == 'first' and k == 0) or (o['darks'] == 'auto' and sc['row'] == 1)
                flat = o['flats'] == 'all' or (o['flats'] == 'auto' and sc['seg'] == 1)
                io.put(TOMO + 'DarkFieldMode', 'Start' if dark else 'None'); io.put(TOMO + 'FlatFieldMode', 'Start' if flat else 'None')   # forced: the GUI may have left 'None'
                io.put(TOMO + 'ReturnRotation', 'Yes' if sc['seg'] == last_seg[(sc['level'], sc['ring'])] else 'No')        # return to start only after the tile's last segment
                io.put(TOMO + 'RotationStart', sc['start'] * 360.0 / o['cpr']); io.put(TOMO + 'RotationStep', step_deg); io.put(TOMO + 'NumAngles', sc['n'])
                t0 = time.time()
                io.put(TOMO + 'StartScan', 1, wait=True, timeout=7 * 24 * 3600)
                path = io.get(name_pv, '/dry/run/%s_%04d.h5' % (fname, attempt), string=True) if name_pv else None
                print('    -> %s  (%.0f s)' % (path, time.time() - t0))
                r = check_file(o, path, 'tile %d L%d r%d s%d attempt %d' % (sc['no'], sc['level'], sc['ring'], sc['seg'], attempt))
                if sc['row'] in o['simulate'] and attempt == 1: r = dict(ok=False, bad_frames=123, ranges=[dict(theta_first=10.0, theta_last=12.5)])   # test hook
                nfr = r.get('frames')
                if r.get('ok') and not r.get('skipped') and nfr is not None and nfr != sc['n']:      # too few (or too many) projections: the acquisition stopped early
                    a0 = sc['start'] * 360.0 / o['cpr']
                    print('    SHORT FILE: %s projections, plan says %d' % (nfr, sc['n']))
                    r = dict(ok=False, short=True, bad_frames=sc['n'] - nfr, ranges=[dict(theta_first=a0 + nfr * step_deg, theta_last=a0 + sc['n'] * step_deg)])
                lost = [] if r.get('ok') else ['%.2f-%.2f' % (x['theta_first'], x['theta_last']) for x in r.get('ranges', [])[:5]]
                res = 'skipped' if r.get('skipped') else 'OK' if r.get('ok') else ('CHECK ERROR: ' + str(r.get('error'))) if r.get('error') else 'SHORT FILE' if r.get('short') else 'BEAM LOSS'
                log_row([time.strftime('%Y-%m-%d %H:%M:%S'), sc['no'], sc['level'], sc['ring'], sc['seg'], attempt, path, res, r.get('bad_frames', ''), ';'.join(lost), round(time.time() - t0)])
                if r.get('ok'):
                    print('    beam check: %s' % ('OK' if not r.get('skipped') else 'skipped'))
                    append_file('good_files.txt', lambda f, new: f.write('%d L%d r%d s%d %s\n' % (sc['no'], sc['level'], sc['ring'], sc['seg'], path)))
                    break
                if r.get('error'):
                    print('    beam check could not run (%s): tile NOT accepted, stopping so nothing is lost' % r['error']); raise SystemExit(1)
                print('    %s: %s lost frames (%s deg) -> %s' % ('SHORT FILE' if r.get('short') else 'BEAM LOSS', r.get('bad_frames'), ', '.join(lost), 'scanning the tile again' if attempt <= o['retries'] else 'giving up'))
                repeats += 1
                if attempt > o['retries']:
                    raise SystemExit('tile %d (L%d r%d s%d) lost the beam %d times: stopped. Resume with --at %d %d %d' % (sc['no'], sc['level'], sc['ring'], sc['seg'], attempt, sc['level'], sc['ring'], sc['seg']))
            per.append(time.time() - t_run - sum(per)); done.append(sc['no'])
            if not DRY:
                try:
                    json.dump(dict(done=done, total=len(todo), repeats=repeats, elapsed=fmt(time.time() - t_run),
                                   eta=fmt(sum(per) / len(per) * (len(todo) - len(done)))), open(os.path.join(HERE, 'progress.json'), 'w'))
                except OSError as e:
                    print('    [progress.json not updated: %s]' % e)
            print('    done %d/%d, elapsed %s, eta %s, repeats so far %d' % (len(done), len(todo), fmt(time.time() - t_run), fmt(sum(per) / len(per) * (len(todo) - len(done))), repeats))
    finally:
        io.put(TOMO + 'DarkFieldMode', orig_dark); io.put(TOMO + 'FlatFieldMode', orig_flat); io.put(TOMO + 'ReturnRotation', orig_ret)
    print('# finished: %d segments, %d repeats, %s' % (len(done), repeats, fmt(time.time() - t_run)))


if __name__ == '__main__':
    run(parse(sys.argv[1:]))
