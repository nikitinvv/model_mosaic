"""High-resolution mosaic scan of the mouse brain (sample mouse_brain_hr_mosaic) at 19-BM.

Plays scan_list.csv (made by make_configs.py: one row per tile, outer ring first on every level)
through 19bm:TomoScan:.  One 360 deg fly per tile, like mosaic_scan_19bm.py for the marmoset, with
the beam-loss check done after EVERY scan: a lost beam means the tile is scanned again (up to
--max-retries times, waiting for the beam first) before the run goes on.

scan_list.csv columns: scan,level,ring,sample_x_mm,sample_y_mm,n_angles,step_count,start_count,note
The rotation step is step_count * 360 / cpr (integer encoder counts, 8192000 per turn), so 180 deg
is exactly angle n_angles/2.

Usage (on the beamline computer, in this folder):
    python mosaic_scan_mouse.py scan_list.csv --dry-run          # print the caputs, move nothing
    python mosaic_scan_mouse.py scan_list.csv                    # whole plan
    python mosaic_scan_mouse.py scan_list.csv 7 20               # scans 7..20
    python mosaic_scan_mouse.py scan_list.csv --at 5 2           # start at level 5 ring 2, continue
    python mosaic_scan_mouse.py scan_list.csv --at 5 2 --only    # only that tile
    python mosaic_scan_mouse.py scan_list.csv --simulate-beamloss 3 --dry-run   # test the repeat logic

Options:
    --exposure S         frame exposure, s (default 0.05)
    --cpr N              encoder counts per 360 deg (default 8192000)
    --base NAME          sample / file base name (default mouse_brain_hr_mosaic); FileName = data/NAME_L<level>_r<ring>_s1
    --darks MODE         auto (default: darks only in scan 1) | first (first scan of this run) | all | none
    --flats MODE         auto (default: own flats at the start of every scan) | none
    --no-beam-check      do not check the files
    --check-cmd CMD      how to run check_beam.py when this machine cannot read the data folder, e.g.
                         "ssh tomo4 /home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python /home/beams2/VNIKITIN/mosaic_modeling/datasets/mouse/hr_plan/check_beam.py"
                         (default: this python with check_beam.py next to this script)
    --path-map FROM TO   replace FROM by TO in the data file path before checking (the data folder as this machine sees it)
    --check-thresh F     frames below F x median signal count as lost (default 0.5)
    --max-retries N      repeats of one tile after beam loss (default 3); after that the run stops
    --beam-settle S      seconds to wait after the beam is back before a repeat (default 60)
    --dry-run            print instead of caput

Files written next to this script: scan_log.csv (every scan attempt and its check), good_files.txt
(the accepted file of every tile), progress.json.  A repeated tile creates a NEW file (the HDF plugin
counter goes on); the bad file stays on disk -- use good_files.txt to pick the right one.
Flat/dark modes are snapshotted at start-up and restored at exit.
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
    o = dict(dry=False, exposure=0.05, cpr=8192000, base='mouse_brain_hr_mosaic', darks='auto', flats='auto', check=True,
             check_cmd=None, path_map=None, thresh=0.5, retries=3, settle=60.0, start=1, end=None, at=None, only=False, simulate=set(), csv=None)
    pos, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a == '--dry-run': o['dry'] = True
        elif a == '--no-beam-check': o['check'] = False
        elif a == '--only': o['only'] = True
        elif a == '--at': o['at'] = (int(argv[i + 1]), int(argv[i + 2])); i += 2
        elif a in ('--exposure', '--check-thresh', '--beam-settle'):
            i += 1; o[{'--exposure': 'exposure', '--check-thresh': 'thresh', '--beam-settle': 'settle'}[a]] = float(argv[i])
        elif a in ('--cpr', '--max-retries'):
            i += 1; o['cpr' if a == '--cpr' else 'retries'] = int(argv[i])
        elif a in ('--base', '--check-cmd'):
            i += 1; o['base' if a == '--base' else 'check_cmd'] = argv[i]
        elif a in ('--darks', '--flats'):
            i += 1
            if argv[i] not in ('auto', 'first', 'all', 'none') or (a == '--flats' and argv[i] in ('first', 'all')):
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
    if o['only'] and o['at'] is None: raise SystemExit('--only needs --at LEVEL RING')
    return o


def load(path):
    with open(path) as f:
        return [dict(no=int(r['scan']), level=int(r['level']), ring=int(r['ring']), sx=float(r['sample_x_mm']), sy=float(r['sample_y_mm']),
                     n=int(r['n_angles']), step=int(r['step_count']), start=int(r['start_count'])) for r in csv.DictReader(f)]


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
        if new: c.writerow(['time', 'scan', 'level', 'ring', 'attempt', 'file', 'result', 'bad_frames', 'lost_ranges_deg', 'seconds'])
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
    if o['at']:
        m = [s for s in scans if (s['level'], s['ring']) == o['at']]
        if not m: raise SystemExit('no tile level %d ring %d in the plan' % o['at'])
        o['start'] = m[0]['no']
        if o['only']: o['end'] = m[0]['no']
    end = o['end'] if o['end'] is not None else scans[-1]['no']
    todo = [s for s in scans if o['start'] <= s['no'] <= end]
    print('# %d of %d tiles (scans %d..%d), exposure %.3f s, sample %s%s' % (len(todo), len(scans), o['start'], end, o['exposure'], o['base'], '  [DRY RUN]' if o['dry'] else ''))
    orig_dark = io.get(TOMO + 'DarkFieldMode', 'Start', string=True); orig_flat = io.get(TOMO + 'FlatFieldMode', 'Start', string=True)
    fp = io.get(TOMO + 'FilePluginPVPrefix', '19bmOrca:HDF1:', string=True)
    name_pv, num_pv = (fp + 'FullFileName_RBV', fp + 'FileNumber') if fp else (None, None)
    try: io.put(TOMO + 'SampleName', o['base'])
    except Exception as e: print('# SampleName not set (%s)' % e)
    t_run, per, done, repeats = time.time(), [], [], 0
    try:
        for k, sc in enumerate(todo):
            fname = 'data/%s_L%02d_r%d_s1' % (o['base'], sc['level'], sc['ring'])      # always under data/
            step_deg = sc['step'] * 360.0 / o['cpr']
            print('[%d/%d] scan %d  L%d r%d  X=%.3f  Y=%.3f  %d angles x %.6f deg  (180 deg = angle %d)' %
                  (k + 1, len(todo), sc['no'], sc['level'], sc['ring'], sc['sx'], sc['sy'], sc['n'], step_deg, round(180.0 / step_deg)))
            for attempt in range(1, o['retries'] + 2):
                wait_for_beam(io)
                if attempt > 1 and o['settle']:
                    print('    repeat %d: settling %.0f s' % (attempt - 1, o['settle']))
                    if not o['dry']: time.sleep(o['settle'])
                io.put(TOMO + 'FileName', fname)
                if attempt == 1 and num_pv: io.put(num_pv, 1)             # repeats keep counting: new file, nothing overwritten
                io.put(TOMO + 'SampleInY', sc['sy']); io.put(TOMO + 'SampleOutY', sc['sy']); io.put(TOMO + 'SampleInX', sc['sx'])
                io.put(TOMO + 'ExposureTime', o['exposure'])
                first = sc['no'] == todo[0]['no'] and attempt >= 1
                dark = (o['darks'] == 'all') or (o['darks'] == 'first' and k == 0) or (o['darks'] == 'auto' and sc['no'] == 1)
                flat = o['flats'] != 'none'
                io.put(TOMO + 'DarkFieldMode', 'Start' if dark else 'None'); io.put(TOMO + 'FlatFieldMode', 'Start' if flat else 'None')   # forced: the GUI may have left 'None'
                io.put(TOMO + 'RotationStart', sc['start'] * 360.0 / o['cpr']); io.put(TOMO + 'RotationStep', step_deg); io.put(TOMO + 'NumAngles', sc['n'])
                t0 = time.time()
                io.put(TOMO + 'StartScan', 1, wait=True, timeout=7 * 24 * 3600)
                path = io.get(name_pv, '/dry/run/%s_%04d.h5' % (fname, attempt), string=True) if name_pv else None
                print('    -> %s  (%.0f s)' % (path, time.time() - t0))
                r = check_file(o, path, 'scan %d L%d r%d attempt %d' % (sc['no'], sc['level'], sc['ring'], attempt))
                if sc['no'] in o['simulate'] and attempt == 1: r = dict(ok=False, bad_frames=123, ranges=[dict(theta_first=10.0, theta_last=12.5)])   # test hook
                lost = [] if r.get('ok') else ['%.2f-%.2f' % (x['theta_first'], x['theta_last']) for x in r.get('ranges', [])[:5]]
                res = 'skipped' if r.get('skipped') else 'OK' if r.get('ok') else ('CHECK ERROR: ' + str(r.get('error'))) if r.get('error') else 'BEAM LOSS'
                log_row([time.strftime('%Y-%m-%d %H:%M:%S'), sc['no'], sc['level'], sc['ring'], attempt, path, res, r.get('bad_frames', ''), ';'.join(lost), round(time.time() - t0)])
                if r.get('ok'):
                    print('    beam check: %s' % ('OK' if not r.get('skipped') else 'skipped'))
                    append_file('good_files.txt', lambda f, new: f.write('%d L%d r%d %s\n' % (sc['no'], sc['level'], sc['ring'], path)))
                    break
                if r.get('error'):
                    print('    beam check could not run (%s): tile NOT accepted, stopping so nothing is lost' % r['error']); raise SystemExit(1)
                print('    BEAM LOSS: %s lost frames (%s deg) -> %s' % (r.get('bad_frames'), ', '.join(lost), 'scanning the tile again' if attempt <= o['retries'] else 'giving up'))
                repeats += 1
                if attempt > o['retries']:
                    raise SystemExit('tile %d (L%d r%d) lost the beam %d times: stopped. Resume with --at %d %d' % (sc['no'], sc['level'], sc['ring'], attempt, sc['level'], sc['ring']))
            per.append(time.time() - t_run - sum(per)); done.append(sc['no'])
            if not DRY:
                try:
                    json.dump(dict(done=done, total=len(todo), repeats=repeats, elapsed=fmt(time.time() - t_run),
                                   eta=fmt(sum(per) / len(per) * (len(todo) - len(done)))), open(os.path.join(HERE, 'progress.json'), 'w'))
                except OSError as e:
                    print('    [progress.json not updated: %s]' % e)
            print('    done %d/%d, elapsed %s, eta %s, repeats so far %d' % (len(done), len(todo), fmt(time.time() - t_run), fmt(sum(per) / len(per) * (len(todo) - len(done))), repeats))
    finally:
        io.put(TOMO + 'DarkFieldMode', orig_dark); io.put(TOMO + 'FlatFieldMode', orig_flat)
    print('# finished: %d tiles, %d repeats, %s' % (len(done), repeats, fmt(time.time() - t_run)))


if __name__ == '__main__':
    run(parse(sys.argv[1:]))
