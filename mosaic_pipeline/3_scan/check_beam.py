#!/usr/bin/env python
"""Quick beam-loss check of 19-BM segment HDF files (tomoscan layout).

Reads a few short pixel rows from every projection (a few seconds for ~30k frames,
since each frame is one uncompressed chunk), subtracts the dark and compares every
frame with the segment median. A beam loss drops the signal to about the dark level;
the sample changes it only modestly, so frames below --thresh x median are flagged.

    python check_beam.py FILE.h5 [FILE2.h5 ...] [--thresh 0.5] [--log beam_check.csv]
                         [--tag "scan 33 L5 r1 seg 1"] [--json]

Exit code 0 = all files OK, 2 = at least one file needs a redo, 1 = could not read.
"""
import argparse, csv, json, os, re, sys, time
import numpy as np
import h5py

# (row, first column) of the sampled pixel runs, as fractions of the frame
SPOTS = [(0.5, 0.5), (0.15, 0.15), (0.15, 0.80), (0.85, 0.15), (0.85, 0.80)]
RUN = 32            # pixels per run
MIN_SIGNAL = 1000.0  # dark-subtracted counts: a scan with less than this had no beam (normal scans: 5000-10000)


def reference(log, ring, path):
    """median signal of the accepted scans of the same ring in the check log (None if unknown)"""
    try:
        v = []
        for row in csv.DictReader(open(log)):
            if row.get('ok') == 'True' and row.get('ring') == str(ring) and row.get('file') != path and row.get('median'):
                m = float(row['median'])
                if m > MIN_SIGNAL: v.append(m)
        return float(np.median(v[-5:])) if v else None
    except Exception:
        return None


def check(path, thresh, min_signal=None, ref_frac=0.3, ref_log=None, min_trans=0.05):
    min_signal = MIN_SIGNAL if min_signal is None else min_signal
    t0 = time.time()
    with h5py.File(path, 'r') as h:
        d = h.get('exchange/data')
        if d is None or d.shape[0] == 0:
            return dict(file=path, frames=0, ok=True, note='no projections in this file (e.g. flats/darks only)')
        n, ny, nx = d.shape
        cols = []
        for fy, fx in SPOTS:
            y = min(ny - 1, int(fy * ny)); x = min(nx - RUN, int(fx * nx))
            cols.append(d[:, y, x:x + RUN].astype(np.float32).mean(1))
        sig = np.mean(cols, 0)
        def spots_mean(ds):
            return float(np.mean([ds[:, min(ny - 1, int(fy * ny)), min(nx - RUN, int(fx * nx)):min(nx - RUN, int(fx * nx)) + RUN].mean()
                                  for fy, fx in SPOTS]))
        dk = h.get('exchange/data_dark'); wh = h.get('exchange/data_white')
        dark = spots_mean(dk) if dk is not None and dk.shape[0] else None
        white = spots_mean(wh) if wh is not None and wh.shape[0] else None
        theta = h['exchange/theta'][()] if 'exchange/theta' in h else np.arange(n, dtype=float)
        cur = float(np.asarray(h['measurement/instrument/source/current'][()]).ravel()[0]) if 'measurement/instrument/source/current' in h else None   # scalar or 1-element array
    base = dark if dark is not None else 0.0
    s = sig - base
    med = float(np.median(s))
    bad = s < thresh * med if med > 0 else np.ones(n, bool)
    ranges = []
    if bad.any():
        idx = np.flatnonzero(bad)
        starts = np.r_[idx[0], idx[1:][np.diff(idx) > 1]]
        ends = np.r_[idx[:-1][np.diff(idx) > 1], idx[-1]]
        for a, b in zip(starts, ends):
            ranges.append(dict(first=int(a), last=int(b), theta_first=float(theta[min(a, len(theta) - 1)]),
                               theta_last=float(theta[min(b, len(theta) - 1)])))
    # absolute tests: the frame test above cannot see a scan that had no beam at all (every frame equals the median)
    t = scan_tag(path); ring = t['ring'] if t else None
    trans = (med / (white - base)) if white and white > base else None
    ref = reference(ref_log, ring, path) if ref_log and ring is not None else None
    reason = []
    if med < min_signal: reason.append('median signal %.0f < %.0f counts (no beam)' % (med, min_signal))
    if ref and med < ref_frac * ref: reason.append('median signal %.0f < %.0f%% of %.0f (earlier scans of ring %s)' % (med, 100 * ref_frac, ref, ring))
    if trans is not None and white - base > min_signal and trans < min_trans: reason.append('transmission %.3f < %.2f' % (trans, min_trans))
    if reason and not bad.all():
        bad = np.ones(n, bool); ranges = []
    if reason and not ranges:
        ranges = [dict(first=0, last=int(n - 1), theta_first=float(theta[0]), theta_last=float(theta[-1]))]
    out = dict(file=path, frames=int(n), bad_frames=int(bad.sum()), ranges=ranges, ok=not bad.any(), reason='; '.join(reason),
               median=med, min=float(s.min()), dark=dark, white=white, ring_current=cur,
               transmission=(med / (white - base)) if white else None, seconds=round(time.time() - t0, 1))
    return out


def scan_tag(path):
    m = re.search(r'_L(\d+)_r(\d+)(?:_s\d+)?_(\d+)\.h5$', os.path.basename(path))
    if not m:
        return None
    lv, rg, num = map(int, m.groups())
    return dict(level=lv, ring=rg, file_number=num, segment=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('files', nargs='+'); p.add_argument('--thresh', type=float, default=0.5)
    p.add_argument('--log', default=None); p.add_argument('--tag', default='')
    p.add_argument('--json', action='store_true')
    p.add_argument('--min-signal', type=float, default=MIN_SIGNAL, help='counts above dark below which the scan counts as lost (default 1000)')
    p.add_argument('--ref-frac', type=float, default=0.3, help='lost if the median is below this fraction of earlier accepted scans of the same ring (needs --log)')
    a = p.parse_args()
    worst = 0
    for f in a.files:
        try:
            r = check(f, a.thresh, a.min_signal, a.ref_frac, a.log)
        except Exception as e:
            r = dict(file=f, ok=False, error=str(e)); worst = max(worst, 1)
        r['tag'] = a.tag
        t = scan_tag(f)
        if t: r.update(t)
        if a.json:
            print(json.dumps(r), flush=True)
        else:
            if 'error' in r:
                print('ERROR %s: %s' % (f, r['error']))
            elif r.get('note'):
                print('--   %s  %s' % (os.path.basename(f), r['note']))
            else:
                v = 'OK  ' if r['ok'] else 'REDO'
                extra = '' if r['ok'] else '  %slost frames %d in %d range(s): %s' % (r.get('reason', '') + ': ' if r.get('reason') else '',
                    r['bad_frames'], len(r['ranges']),
                    ', '.join('%.2f-%.2f deg' % (x['theta_first'], x['theta_last']) for x in r['ranges'][:5]))
                tr = '  T=%.2f' % r['transmission'] if r.get('transmission') else ''
                print('%s %s  frames %d  median %.0f  min %.0f%s  (%.1fs)%s'
                      % (v, os.path.basename(f), r['frames'], r['median'], r['min'], tr, r['seconds'], extra))
                if not r['ok'] and t:
                    print('     rerun:  python mosaic_scan_mouse.py scan_list.csv --at %d %d --only' % (t['level'], t['ring']))
        if not r.get('ok'):
            worst = max(worst, 2 if 'error' not in r else 1)
        if a.log:
            new = not os.path.exists(a.log)
            with open(a.log, 'a', newline='') as fh:
                w = csv.writer(fh)
                if new:
                    w.writerow(['time', 'file', 'tag', 'level', 'ring', 'segment', 'frames', 'bad_frames', 'ok', 'median', 'min', 'ranges_deg', 'error'])
                w.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), f, a.tag, r.get('level'), r.get('ring'), r.get('segment'),
                            r.get('frames'), r.get('bad_frames'), r.get('ok'), r.get('median'), r.get('min'),
                            ';'.join('%.3f-%.3f' % (x['theta_first'], x['theta_last']) for x in r.get('ranges', [])), r.get('error', '')])
    sys.exit(worst)


if __name__ == '__main__':
    main()
