"""How often each track-linking rule (scorer.track_link) links a streak to
unrelated ones: every streak is compared with the streaks of other times
(the clock shifted by --shift seconds, both ways), where any link is chance.
Also lists the meteors and possibles that each rule links at the true time.

    python -m tools.track_chance [--night NIGHT] [--shift 600 1200]

Reads the results database ($ALLSKY_METEORS_HOME/meteors.sqlite) and needs
the lens config, as the scorer does.
"""

import argparse
import sqlite3
from collections import Counter
from datetime import datetime

import numpy

from allsky_meteors import scorer


def load(db, night, lens):
    where, args = ('where night = ?', (night,)) if night else ('', ())
    rows = db.execute(f'select id, image_id, frame_time, x1, y1, x2, y2, cls from detections {where} '
                      'order by frame_time', args).fetchall()
    out = []
    for r in rows:
        a, b = lens.to_vec(r[3], r[4]), lens.to_vec(r[5], r[6])
        nv = numpy.cross(a, b)
        nn = float(numpy.linalg.norm(nv))
        out.append({'id': r[0], 'image': r[1], 'time': r[2], 't': datetime.fromisoformat(r[2]).timestamp(),
                    'cls': r[7], 'ends': (a, b), 'normal': nv / nn if nn > 1e-6 else None})
    return out


def links(rows, shift):
    """{rule: set of row indices linked} with the others' clock moved by shift."""
    ts = numpy.array([r['t'] for r in rows])
    order = numpy.argsort(ts)
    ts_sorted = ts[order]
    found = {}
    for i, r in enumerate(rows):
        if r['normal'] is None:
            continue
        lo = numpy.searchsorted(ts_sorted, r['t'] + shift - scorer.TRACK_WINDOW_S)
        hi = numpy.searchsorted(ts_sorted, r['t'] + shift + scorer.TRACK_WINDOW_S, side='right')
        cands = [rows[k] for k in order[lo:hi]]
        if shift:
            # the frame nearest the shifted time stands in for "the same frame"
            same = min((abs(o['t'] - r['t'] - shift), o['image']) for o in cands)[1] if cands else None
        else:
            same = r['image']
        for o in cands:
            if o is r:
                continue
            rule = scorer.track_link(r['ends'], r['normal'], o['ends'], o['normal'],
                                     o['image'] == same, o['cls'] in scorer.TRACK_VETOED)
            if rule:
                found.setdefault(rule, set()).add(i)
                break
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--night')
    ap.add_argument('--shift', type=int, nargs='+', default=[600, 1200])
    args = ap.parse_args()
    ctx = scorer.Context()
    ctx.mask((976, 1304))
    db = sqlite3.connect(scorer.HOME / 'meteors.sqlite')
    rows = load(db, args.night, ctx.lens)
    n = sum(r['normal'] is not None for r in rows)
    print(f'{n} streaks')
    chance = Counter()
    for s in args.shift:
        for sign in (1, -1):
            for rule, idx in links(rows, sign * s).items():
                chance[rule] += len(idx)
    runs = 2 * len(args.shift)
    print('chance links per streak, clock shifted', args.shift, 's both ways:')
    for rule in ('same frame', 'touching', 'on track', 'follows on'):
        print(f'  {rule:10s} {chance[rule] / runs:7.1f} streaks  ({chance[rule] / runs / n:.2%})')
    print('meteors and possibles linked at the true time:')
    for rule, idx in links(rows, 0).items():
        hits = [rows[i] for i in idx if rows[i]['cls'] in ('meteor', 'possible')]
        for r in hits:
            print(f'  {rule:10s} {r["time"][:19]} {r["cls"]} #{r["id"]}')


if __name__ == '__main__':
    main()
