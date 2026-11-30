"""How well do streaks line up with predicted satellite paths?

For every streak of a night (any class) in a time window, find the satellite
whose predicted path during the exposure best fits the streak: the larger of
the two ends' perpendicular offsets from the path, requiring the streak to
overlap the path's span. Done at the true time and with the clock shifted by
--shift seconds (a chance-match control), and optionally with an alternative
lens geometry.

  python -m tools.sat_accuracy 2026-11-29 --start '2026-11-29 17:30' --end '2026-11-29 21:40' \
      [--alt-lens 937,0,40,7]
"""
import argparse
import math
import sqlite3
from collections import Counter
from datetime import timedelta

import numpy

from allsky_meteors import db, lens as lensmod, scorer
from allsky_meteors.satellites import SatelliteVeto, OVERLAP_DEG


def best_offset(veto, v1, v2, frame_end, exposure_s):
    start = frame_end - timedelta(seconds=exposure_s + 2.0)
    end = frame_end + timedelta(seconds=0.5)
    dirs, idx = veto.tracks(start, end)
    if not len(idx):
        return None
    p0, p1 = dirs[:, 0, :], dirs[:, -1, :]
    normal = numpy.cross(p0, p1)
    span = numpy.linalg.norm(normal, axis=1)
    keep = span > math.sin(math.radians(0.2))
    p0, p1, normal, idx = p0[keep], p1[keep], normal[keep] / span[keep, None], idx[keep]
    arc = numpy.degrees(numpy.arctan2(numpy.linalg.norm(numpy.cross(p0, p1), axis=1), numpy.sum(p0 * p1, axis=1)))
    offs, along = [], []
    for v in (v1, v2):
        offs.append(numpy.abs(numpy.degrees(numpy.arcsin(numpy.clip(normal @ v, -1, 1)))))
        along.append(numpy.degrees(numpy.arctan2(numpy.sum(normal * numpy.cross(p0, v), axis=1), p0 @ v)))
    off = numpy.maximum(*offs)
    lo, hi = numpy.minimum(*along), numpy.maximum(*along)
    ok = (hi > -OVERLAP_DEG) & (lo < arc + OVERLAP_DEG)
    if not ok.any():
        return None
    b = numpy.argmin(numpy.where(ok, off, numpy.inf))
    # along-track: where the streak's middle sits relative to the predicted span
    return veto.names[idx[b]], float(off[b]), float((lo[b] + hi[b]) / 2 - arc[b] / 2), float(arc[b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('night'); ap.add_argument('--start'); ap.add_argument('--end')
    ap.add_argument('--shift', type=float, default=600)
    ap.add_argument('--alt-lens', help='diameter,offset_x,offset_y,azimuth')
    a = ap.parse_args()

    cfg = scorer.indi_config()
    res = sqlite3.connect(scorer.HOME / 'meteors.sqlite'); res.row_factory = sqlite3.Row
    dets = [dict(r) for r in res.execute(
        'select image_id, frame_time, cls, reason, x1, y1, x2, y2 from detections '
        'where night = ? and frame_time between ? and ? order by frame_time', (a.night, a.start, a.end))]
    rows = {r['id']: r for r in db.query('select id, createDate, exposure, width, height from image where id in (%s)'
                                         % ','.join(str(d['image_id']) for d in dets))}
    w, h = next(iter(rows.values()))['width'], next(iter(rows.values()))['height']
    lenses = {'solved': lensmod.from_indi_config(cfg, w, h)}
    if a.alt_lens:
        d, ox, oy, az = map(float, a.alt_lens.split(','))
        lenses['old'] = lensmod.Lens(w, h, d, ox, oy, az)
    veto = SatelliteVeto(scorer.HOME / 'celestrak-active.csv', float(cfg['LOCATION_LATITUDE']),
                         float(cfg['LOCATION_LONGITUDE']), float(cfg.get('LOCATION_ELEVATION', 0)))
    print(f'{len(dets)} streaks', dict(Counter(d['cls'] for d in dets)))
    bins = (0.25, 0.5, 1.0, 1.5, 3.0)
    for lname, L in lenses.items():
        for shift in (0.0, a.shift):
            offs, along, names, by_cls = [], [], [], Counter()
            for d in dets:
                row = rows[d['image_id']]
                fe = scorer.frame_end(row) + timedelta(seconds=shift)
                v1, v2 = L.to_vec(d['x1'], d['y1']), L.to_vec(d['x2'], d['y2'])
                m = best_offset(veto, v1, v2, fe, float(row['exposure']))
                o = m[1] if m else 99.0
                offs.append(o)
                if o < 0.5:
                    along.append(m[2]); names.append(m[0]); by_cls[d['cls']] += 1
            offs = numpy.array(offs)
            cum = '  '.join(f'<{b}deg {int((offs < b).sum())}' for b in bins)
            print(f'{lname:6s} shift {shift:+5.0f}s: {cum}')
            if shift == 0 and along:
                print(f'    matched <0.5deg by class: {dict(by_cls)}; along-track centre offset median {numpy.median(along):+.2f} deg')
                print('    e.g.', ', '.join(sorted(set(names))[:12]))


if __name__ == '__main__':
    main()
