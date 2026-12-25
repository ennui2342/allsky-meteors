"""Meteor scorer: CLI and pipeline. Runs on the Pi with indi-allsky's Python
(numpy, opencv, sgp4, ephem are already in its virtualenv):

  PY=~/indi-allsky/virtualenv/indi-allsky/bin/python
  $PY -m allsky_meteors.scorer run              new night frames since last run
  $PY -m allsky_meteors.scorer night 2026-11-21 [--force]   one night (dayDate)
  $PY -m allsky_meteors.scorer frame IMAGE_ID   one frame, verbose
  $PY -m allsky_meteors.scorer inject 2026-11-21 [--n 300] [--synthetic]  recall test
  $PY -m allsky_meteors.scorer report [2026-11-21]

For each night frame (with its neighbours): find streaks of new light
(detect.py); reject ones that continue into a neighbouring frame (satellites,
aircraft), lie on a known satellite's path (satellites.py) or look like
aircraft strobes; measure the rest and give each

  conf       0-100, how meteor-like (class meteor >= 65, possible >= 45)
  spectacle  0-100, how good a meteor: brightness, length, altitude, shower

Results go to ~/allsky-meteors/meteors.sqlite with a crop and a marked full
frame per streak under ~/allsky-meteors/YYYY-MM-DD/.
After each pass, public/ there gets meteors.json and images of the meteors
alone, for a web page (publish.py; `publish` rewrites it on its own).
"""

import argparse
import json
import logging
import math
import os
import random
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy

from . import astro, db, detect, showers
from .lens import angle_between, from_indi_config
from .publish import PUBLISH_NIGHTS, publish

logger = logging.getLogger('allsky_meteors')

PROFILES = Path(__file__).resolve().parents[1] / 'data' / 'nsucp_profiles.npy'
HOME = Path(os.environ.get('ALLSKY_METEORS_HOME', Path.home() / 'allsky-meteors'))
MAX_NEIGHBOUR_GAP_S = 20.0   # beyond the neighbour's own exposure
CONT_FRACTION = 0.4          # of the 6 deg beyond an end lit in a neighbour = moving object
BEADS_MIN = 5                # aircraft: this many strobe peaks...
BEAD_DENSITY_MIN = 3.0       # ...at least this many per 100 px
COLOUR_VAR_MIN = 0.15        # aircraft: red/green alternation along the trail
# aircraft: red beacon and green nav light alternating along the trail. Set
# 2026-11-30 from nights before the white-balance change: good meteors 0-2
# flips, satellites <= 3, an aircraft that got through as a meteor 13.
# Rechecked 2026-12-15 on the frames since the change (nights 11-30..12-14,
# mostly 12-07 and 12-11): aircraft flip more (47 % >= 5, was 15 %), meteors and
# possibles still 0-2, satellites 0-4 bar one glinting LARES pass (6), so this
# and COLOUR_VAR_MIN stay (meteors and possibles colour_var <= 0.16, none with
# 3+ beads).
COLOUR_FLIPS_MIN = 5
RIPPLE_REL_MIN = 0.25        # aircraft: strobe beads (profile swing / level)...
RIPPLE_MIN = 1.5             # ...and in noise units, so faint noisy trails don't count
RIPPLE_BEADS_MIN = 3         # ...and repeated peaks: one flare on a short meteor isn't a strobe
# aircraft: separate flashes carrying on beyond the streak's ends in its own
# frame (detect.flash_train), both ends together. The rules above see only the
# streak: 2026-12-22 17:49:23, a 25 deg row of some 15 flashes, was published
# from a 4 deg piece with two of them.
FLASHES_MIN = 4
FLASH_EXT_DEG = 15.0         # how far beyond each end to look
SIDE_RATIO_MAX = 0.5         # cloud: glow beside the line this bright relative to it
LOCAL_ACTIVITY_MAX = 0.1     # cloud: share of the sky around the streak that changed
                             # (2026-11-21 moonlit wisps 0.16-0.91; meteor 0.005)
SKY_NOISE_MAX = 5.0          # cloud: noise of the whole new-light image, 8-bit DN, when
                             # the sky changes all over (clear nights <= 3.4, real
                             # meteors 0.5-1.5)...
# ...unless the streak itself is a long, thin, clean line: cloud dims a bright
# meteor but doesn't distort it. Injected into cloudy and wet nights, 47 of 61
# bright meteors vetoed for noise or wet would pass this, and no real wet or
# noise artefact scoring 45+ on eight nights does (glints are short and fat,
# elongation 5-8). Wet isn't overridden: drops distort what they show.
CLEAN_ELONG_MIN = 15.0
CLEAN_LENGTH_MIN_DEG = 8.0
CLEAN_SIDE_MAX = 0.15
CLEAN_SNR_MIN = 10.0
TWILIGHT_SUN_ALT = -12.0     # sun higher than this: sky too bright to show off a meteor
EDGE_PX = 20                 # streak this close to the mask edge (trees, house, rim)
# track linking, in sky coordinates (great circles from the lens model, so
# fisheye curvature doesn't matter): a meteor or possible is one moving
# object with a streak in another frame within TRACK_WINDOW_S if...
TRACK_WINDOW_S = 40
TRACK_PERP_DEG = 1.0         # ...both its ends lie this close to our great circle...
TRACK_NEAR_DEG = 45.0        # ...not too far along it...
# ...or an end of one touches an end of the other, the two paths roughly in
# line: an aircraft that turns between frames leaves its great circle but its
# trails still meet end to end (2026-11-29 21:13:33, ends 7 px apart)
TRACK_TOUCH_DEG = 2.5
TRACK_TOUCH_ANGLE_DEG = 30
# Two looser links, only to a streak already vetoed as a moving object
# (TRACK_VETOED), which is far more likely to be the same object than chance:
# - the same frame, touching end to end: a bent aircraft trail that merged as
#   two streaks, one vetoed (2026-12-11 20:52:24, 1.5 deg apart, in line);
# - the same or another frame, following on along the vetoed streak's own great circle
#   (the longer streak's circle: a short piece's direction is poorly fixed),
#   heading the same way. Aircraft paths curve, so wider than TRACK_PERP_DEG
#   (2026-12-11 18:14:41: 1.6 deg off, 12 deg on, 6 deg turned).
TRACK_VETOED = ('aircraft', 'moving', 'satellite')
TRACK_FOLLOW_PERP_DEG = 2.0
TRACK_FOLLOW_NEAR_DEG = 15.0
TRACK_FOLLOW_ANGLE_DEG = 15.0
# In the same frame that catches a strobing aircraft whose trail split at a
# dim stretch between flashes: 2026-12-13 17:11:31, the beaded half vetoed,
# the other half (two beads) published as a meteor, 4.6 deg on, 4 deg turned.
# Bump TRACK_RULES when these rules change: `run` then relinks the last
# PUBLISH_NIGHTS nights once (no re-analysis, so no frame is rescored with a
# mask or lens that has changed since).
TRACK_RULES = 1
# wet dome: this many per mille of the sky within WET_RADIUS_PX of the streak
# went dark between frames in drop-shaped patches (detect.dark_patches).
# Local, as moonlit cloud drifting at one side of a clear frame does the same.
# Set 2026-12-13: glints in raindrops published as meteors on 2026-11-30 and
# 12-02 were at 4.6-28 and other glints there down to 3.5; real meteors 0.
# The glare round a bright Moon flickers too: injection test on 2026-11-20,
# 3 of 200 meteors vetoed, all beside the Moon.
WET_RADIUS_PX = 150          # ~25 deg
WET_DARK_MIN = 3.0
# wet dome, one drop: a drop's dark patch in both neighbours that goes away for
# one frame is "new light" with nothing lit in the frame itself (2026-12-19
# 20:46:23, published as an Ursid). detect.own_light, 2026-12-22: six real
# trails scored meteor 0.98-1.05, the two drops -0.04 and -1.43.
OWN_LIGHT_MIN = 0.5
# bump when a rule change should reach nights already scored: `run` re-analyses
# the meteors and possibles of the last PUBLISH_NIGHTS nights scored under
# older rules (recheck), at most RECHECK_FRAMES frames a pass
# (not for the own_light veto, 2026-12-22: nights before the camera was turned
# on 12-16 can't be re-analysed with today's lens and mask)
RULES = 3
RECHECK_FRAMES = 60
# ...without the satellite veto for frames older than this: today's orbits run
# back weeks are too loose for a 0.75 deg match (2026-11-23 17:37:26, a meteor
# the first pass passed, rechecked on 12-13 as TANDEM-X 0.69 deg off), and
# the first pass had that night's orbits
RECHECK_SATS_DAYS = 3
# frames can reach a SyncAPI receiver late and out of order (an outage, then
# upload_sync.py re-sends them newest first): `run` re-scores frames of the last
# LATE_NIGHTS nights that got a neighbour after they were scored (late), at
# most LATE_FRAMES a pass
LATE_NIGHTS = 8
LATE_FRAMES = 400
EVEN_TAPER = 0.5             # meteor class needs this much fade...
EVEN_FLAT_CV = 0.25          # ...or this much brightness variation
METEOR_CONF = 65
POSSIBLE_CONF = 45


# --------------------------------------------------------------------------- setup

def indi_config():
    """indi-allsky's settings, or on a SyncAPI receiver (whose own config
    isn't the camera's) the JSON file ALLSKY_METEORS_CONFIG with the keys
    used here: LOCATION_LATITUDE/LONGITUDE/ELEVATION, IMAGE_FOLDER,
    DETECT_MASK, IMAGE_FLIP_V/H, LENS_AZIMUTH, VIRTUALSKY offsets."""
    path = os.environ.get('ALLSKY_METEORS_CONFIG')
    if path:
        return json.loads(Path(path).read_text())
    return json.loads(db.query('select data from config order by id desc limit 1')[0]['data'])


def open_db():
    HOME.mkdir(parents=True, exist_ok=True)
    # a manual `night --force` and the scheduled `run` can overlap: wait for
    # the other's write rather than fail with "database is locked"
    con = sqlite3.connect(HOME / 'meteors.sqlite', timeout=300)
    con.executescript('''
        create table if not exists processed (
            image_id integer primary key, night text, frame_time text, status text,
            n_streaks integer, ms integer);
        create table if not exists detections (
            id integer primary key, image_id integer, night text, frame_time text, file text,
            x1 real, y1 real, x2 real, y2 real, cls text, reason text, conf integer, spectacle integer,
            shower text, features text, crop text, marked text, published integer default 0,
            label text);
        create index if not exists det_night on detections(night);
        create table if not exists scored_with (
            image_id integer primary key, neighbours text);
    ''')
    return con


class Context:
    def __init__(self):
        self.cfg = indi_config()
        self.lat = float(self.cfg['LOCATION_LATITUDE'])
        self.lon = float(self.cfg['LOCATION_LONGITUDE'])
        self.elev = float(self.cfg.get('LOCATION_ELEVATION', 0))
        self.image_dir = Path(self.cfg['IMAGE_FOLDER'])
        self._mask = None
        self.lens = None
        self._sats = None
        self._cache = {}

    def mask(self, shape):
        if self._mask is None:
            path = self.cfg.get('DETECT_MASK')
            m = cv2.imread(path, cv2.IMREAD_GRAYSCALE) if path else None
            if m is None:
                raise SystemExit(f'no detection mask at {path!r}: the scorer needs DETECT_MASK')
            # the mask is in raw sensor orientation; saved frames are flipped
            # both ways (IMAGE_FLIP_V + IMAGE_FLIP_H = 180 degrees)
            if self.cfg.get('IMAGE_FLIP_V'):
                m = cv2.flip(m, 0)
            if self.cfg.get('IMAGE_FLIP_H'):
                m = cv2.flip(m, 1)
            m = cv2.erode(m, numpy.ones((7, 7), numpy.uint8))
            self._mask = m > 127
            self.mask_idx = numpy.flatnonzero(self._mask)[::7]
            self.edge_dist = cv2.distanceTransform(self._mask.astype(numpy.uint8), cv2.DIST_L2, 5)
            self.lens = from_indi_config(self.cfg, shape[1], shape[0])
        return self._mask

    @property
    def sats(self):
        if self._sats is None:
            from .satellites import SatelliteVeto
            self._sats = SatelliteVeto(HOME / 'celestrak-active.csv', self.lat, self.lon, self.elev)
        return self._sats

    def load(self, row):
        """Decoded frame (BGR, gray) for an image row, cached for neighbours."""
        if row['id'] in self._cache:
            return self._cache[row['id']]
        img = cv2.imread(str(self.image_dir / row['filename']))
        val = None if img is None else (img, detect.gray(img))
        self._cache[row['id']] = val
        if len(self._cache) > 4:
            self._cache.pop(next(iter(self._cache)))    # oldest loaded
        return val


def frame_rows(where, args=(), order='createDate, id'):
    """Night frames in the order they were taken. Ids are in order of arrival,
    which differs on a SyncAPI receiver when frames are re-sent."""
    return db.query('select id, filename, createDate, exposure, gain, moonmode, detections, dayDate, camera_id '
                    f'from image where night = 1 and {where} order by {order}', args)


def frame_end(row):
    """createDate is local time when the frame was read out (end of exposure):
    the Pi's, or a SyncAPI receiver's (it shifts times into its own zone), so
    run with TZ set to match."""
    return datetime.fromisoformat(row['createDate']).astimezone()


def adjacent(a, b):
    """Are rows a and b consecutive exposures (b after a)?"""
    gap = (frame_end(b) - frame_end(a)).total_seconds()
    return 0 < gap <= float(b['exposure']) + MAX_NEIGHBOUR_GAP_S


def neighbours(rows, i):
    """The exposures just before and after rows[i], None where there's a gap."""
    prev_row = rows[i - 1] if i > 0 and adjacent(rows[i - 1], rows[i]) else None
    next_row = rows[i + 1] if i + 1 < len(rows) and adjacent(rows[i], rows[i + 1]) else None
    return prev_row, next_row


def with_neighbours(image_id):
    """(row, previous, next) of one night frame, or None."""
    rows = frame_rows('id = ?', (image_id,))
    if not rows:
        return None
    t = datetime.fromisoformat(rows[0]['createDate'])
    rows = frame_rows('createDate between ? and ?', tuple(
        (t + timedelta(minutes=m)).isoformat(' ') for m in (-3, 3)))
    i = [r['id'] for r in rows].index(image_id)
    return (rows[i], *neighbours(rows, i))


def ids(rows):
    return {r['id'] for r in rows if r is not None}


# --------------------------------------------------------------------------- analysis

def _vecs(ctx, s):
    return ctx.lens.to_vec(*s['p1']), ctx.lens.to_vec(*s['p2'])


def _along(v_start, normal, w):
    return math.degrees(math.atan2(float(numpy.dot(normal, numpy.cross(v_start, w))), float(numpy.dot(v_start, w))))


def extension_points(ctx, s, mask, ext_deg, gap_deg=0.4, step_deg=0.2):
    """Pixels along the streak's great circle beyond each end, out to
    ext_deg, inside the mask: {'start': Nx2, 'end': Nx2}."""
    v1, v2 = _vecs(ctx, s)
    normal = numpy.cross(v1, v2)
    if numpy.linalg.norm(normal) < 1e-9:
        return {}
    normal /= numpy.linalg.norm(normal)
    toward = numpy.cross(normal, v1)       # from v1 towards v2
    length = float(angle_between(v1, v2))
    ext, gap, step = (math.radians(v) for v in (ext_deg, gap_deg, step_deg))
    h, w = mask.shape
    out = {}
    for name, thetas in (('end', numpy.arange(length + gap, length + ext, step)),
                         ('start', -numpy.arange(gap, ext, step))):
        vec = numpy.outer(numpy.cos(thetas), v1) + numpy.outer(numpy.sin(thetas), toward)
        from .lens import vec_to_altaz
        alt, az = vec_to_altaz(vec)
        x, y = ctx.lens.to_xy(alt, az)
        xi, yi = numpy.round(x).astype(int), numpy.round(y).astype(int)
        ok = (alt > 0) & (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        ok[ok] = mask[yi[ok], xi[ok]]
        out[name] = numpy.stack([x[ok], y[ok]], axis=1)
    return out


def continuation(ctx, s, mask, nb_diffs):
    """Does new light in a neighbouring frame carry on along this streak's
    great circle beyond either end? A satellite or aircraft moves on into the
    next frame (and came from the previous one); a meteor doesn't.
    -> description or None."""
    length = math.degrees(float(angle_between(*_vecs(ctx, s))))
    pts = extension_points(ctx, s, mask, ext_deg=max(length, 6.0))
    best = {}
    for label, dn, sn in nb_diffs:
        for end, p in pts.items():
            frac, n = detect.extension_signal(dn, sn, p)
            best[f'{label[0]}{end[0]}'] = (round(frac, 2), n)
            if n >= 10 and frac >= CONT_FRACTION:
                return f'continues past its {end} in the {label} frame ({frac:.0%} of {n} px)', best
    return None, best


def parallel_pairs(streaks):
    """Indices of streaks with a close parallel companion: an aircraft's
    navigation lights draw two or three side by side."""
    flagged = set()
    for i, a in enumerate(streaks):
        da = (a['p2'] - a['p1']) / a['len']
        for j in range(i + 1, len(streaks)):
            b = streaks[j]
            db = (b['p2'] - b['p1']) / b['len']
            if abs(float(numpy.dot(da, db))) < math.cos(math.radians(4)):
                continue
            mid_b = (b['p1'] + b['p2']) / 2
            off = mid_b - a['p1']
            perp = abs(float(off[0] * -da[1] + off[1] * da[0]))
            if 2.0 < perp < 30.0:
                flagged.update((i, j))
    return flagged


def moon_altaz(ctx, when):
    import ephem
    o = ephem.Observer()
    o.lat, o.lon, o.elevation = str(ctx.lat), str(ctx.lon), ctx.elev
    o.date = when.astimezone(timezone.utc).replace(tzinfo=None)
    m = ephem.Moon(o)
    return float(m.alt), float(m.az), float(m.phase)


def clip01(x):
    return min(max(x, 0.0), 1.0)


def score(f):
    """Heuristic meteor confidence and spectacle from features. Weights are a
    starting point, tuned on the 2026-11-20 night (one meteor among ~40
    aircraft and cloud lines), to be replaced by a classifier trained on
    labels.

    Taper carries most weight: a meteor brightens and fades within the
    exposure, while an aircraft's steady light (or a satellite's) runs at an
    even brightness to where the exposure cut it off."""
    c = 40.0
    c += 30 * clip01((f['taper'] - 0.3) / 0.4)           # faded ends
    c += 10 * clip01((f['elong'] - 5) / 20)              # thin and straight
    c += 10 * clip01((f['peak_snr'] - 5) / 20)
    c += 10 if f.get('shower') else 0
    if f['beads'] >= RIPPLE_BEADS_MIN:
        c -= 20 * clip01((f['ripple_rel'] - 0.15) / 0.1)  # strobe ripple
    c -= 20 * clip01((f['dashed'] - 0.2) / 0.3)          # dashes
    c -= 15 * clip01((f['side_ratio'] - 0.25) / 0.25)    # cloud glow alongside
    c -= 10 if f['coverage'] < 0.6 else 0                # broken up
    c -= 10 if f['fwhm_px'] > 8 else 0                   # fat: cloud edge, glow
    c -= 10 if f.get('moon_sep_deg', 180) < 20 else 0    # Moon glare
    c -= 15 if f.get('edge_px', 99) < EDGE_PX else 0      # against the trees / mask edge
    conf = int(round(min(max(c, 0), 100)))
    sp = (35 * clip01(math.log10(max(f['flux'], 1)) / 4) + 30 * clip01(f['length_deg'] / 40)
          + 15 * clip01(f['peak_snr'] / 60) + 10 * clip01(f['alt_mid_deg'] / 60) + (10 if f.get('shower') else 0))
    return conf, int(round(sp))


def clean_line(f):
    """A long, thin streak with no glow beside it, clear of the noise."""
    return (f['elong'] >= CLEAN_ELONG_MIN and f['length_deg'] >= CLEAN_LENGTH_MIN_DEG
            and f['side_ratio'] <= CLEAN_SIDE_MAX and f['peak_snr'] >= CLEAN_SNR_MIN)


def shape_veto(f):
    """Vetoes that need only the streak's own features (no neighbouring
    frames): aircraft strobes and lights, cloud. -> (cls, reason) or
    (None, None)."""
    if f['beads'] >= BEADS_MIN and f['bead_density'] >= BEAD_DENSITY_MIN:
        return 'aircraft', f'beaded trail ({f["beads"]} strobe peaks)'
    if f['colour_var'] >= COLOUR_VAR_MIN and f['beads'] >= 3:
        return 'aircraft', f'red/green lights (colour variation {f["colour_var"]})'
    if f.get('colour_flips', 0) >= COLOUR_FLIPS_MIN:
        return 'aircraft', f'red/green lights alternating ({f["colour_flips"]} swaps)'
    if f['ripple_rel'] >= RIPPLE_REL_MIN and f['ripple'] >= RIPPLE_MIN and f['beads'] >= RIPPLE_BEADS_MIN:
        return 'aircraft', f'strobe ripple ({f["ripple_rel"]})'
    if f['local_activity'] >= LOCAL_ACTIVITY_MAX:
        return 'cloud', f'sky changing around it ({f["local_activity"]:.0%})'
    if f['sigma'] >= SKY_NOISE_MAX and not clean_line(f):
        return 'cloud', f'sky changing all over (noise {f["sigma"]})'
    if f['side_ratio'] >= SIDE_RATIO_MAX:
        return 'cloud', f'glow beside the line ({f["side_ratio"]})'
    # after the cloud rules: blobs of moonlit cloud can line up like flashes
    if f.get('flashes_beyond', 0) >= FLASHES_MIN:
        return 'aircraft', f'flashes carry on beyond its ends ({f["flashes_beyond"]})'
    if f['dashed'] >= 0.4 and f['runs'] >= 4:
        return 'aircraft', f'dashed trail (periodicity {f["dashed"]})'
    return None, None


def edge_px(ctx, s, n=9):
    """Closest approach of the streak to the mask edge, px."""
    t = numpy.linspace(0, 1, n)
    xs = numpy.clip((s['p1'][0] + t * (s['p2'][0] - s['p1'][0])).round().astype(int), 0, ctx.edge_dist.shape[1] - 1)
    ys = numpy.clip((s['p1'][1] + t * (s['p2'][1] - s['p1'][1])).round().astype(int), 0, ctx.edge_dist.shape[0] - 1)
    return round(float(ctx.edge_dist[ys, xs].min()), 1)


def link_tracks(db, night, lens):
    """A meteor or possible that lines up with a streak in another frame
    within TRACK_WINDOW_S is one object moving across frames (a satellite or
    aircraft whose exposures leave gaps too long for the continuation test,
    e.g. 6 s exposures every 15 s at dusk), as is one that touches a vetoed
    streak in its own frame (track_link). Reclasses them as moving."""
    rows = db.execute('select id, image_id, frame_time, x1, y1, x2, y2, cls from detections where night = ?'
                      ' order by frame_time', (night,)).fetchall()
    t = [datetime.fromisoformat(r[2]).timestamp() for r in rows]
    ends = [(lens.to_vec(r[3], r[4]), lens.to_vec(r[5], r[6])) for r in rows]
    normals = []
    for a, b in ends:
        nv = numpy.cross(a, b)
        nn = float(numpy.linalg.norm(nv))
        normals.append(nv / nn if nn > 1e-6 else None)

    n = 0
    for i, r in enumerate(rows):
        if r[7] not in ('meteor', 'possible') or normals[i] is None:
            continue
        for j, o in enumerate(rows):
            rule = abs(t[j] - t[i]) <= TRACK_WINDOW_S and track_link(
                ends[i], normals[i], ends[j], normals[j], o[1] == r[1], o[7] in TRACK_VETOED)
            if rule:
                db.execute("update detections set cls = 'moving', conf = 0, reason = ? where id = ?",
                           (f'on one track with #{o[0]} ({o[2][11:19]}, {rule})', r[0]))
                n += 1
                break
    db.commit()
    return n


def _off_circle(normal, points):
    """Largest angle (deg) of points from the great circle with this normal."""
    return max(abs(math.degrees(math.asin(min(1.0, abs(float(normal @ p)))))) for p in points)


def track_link(ends_i, normal_i, ends_j, normal_j, same_frame, j_vetoed):
    """Is streak i (a candidate) the same moving object as streak j? -> the
    rule that says so, or None. Ends are sky unit vectors, normals their
    great circles' (None for a dot)."""
    near = min(math.degrees(float(angle_between(p, q))) for p in ends_j for q in ends_i)
    between = (math.degrees(math.acos(min(1.0, abs(float(normal_i @ normal_j)))))
               if normal_j is not None else 90.0)
    touching = near <= TRACK_TOUCH_DEG and between <= TRACK_TOUCH_ANGLE_DEG
    if same_frame:
        if not j_vetoed:
            return None
        if touching:
            return 'same frame'
        return 'same frame, follows on' if _follows_on(ends_i, normal_i, ends_j, normal_j, near, between) else None
    if touching:
        return 'touching'
    if _off_circle(normal_i, ends_j) <= TRACK_PERP_DEG and near <= TRACK_NEAR_DEG:
        return 'on track'
    if not j_vetoed:
        return None
    return 'follows on' if _follows_on(ends_i, normal_i, ends_j, normal_j, near, between) else None


def _follows_on(ends_i, normal_i, ends_j, normal_j, near, between):
    """Does streak i carry on along streak j's path (heading the same way)?"""
    if normal_j is None or near > TRACK_FOLLOW_NEAR_DEG or between > TRACK_FOLLOW_ANGLE_DEG:
        return False
    span_i = math.degrees(float(angle_between(*ends_i)))
    span_j = math.degrees(float(angle_between(*ends_j)))
    longer, points = (normal_j, ends_i) if span_j >= span_i else (normal_i, ends_j)
    return _off_circle(longer, points) <= TRACK_FOLLOW_PERP_DEG


def analyse(ctx, row, prev_row, next_row, use_sats=True, frame=None):
    """Streaks in one frame -> (status, [detection dicts]). `frame` overrides
    the decoded current frame (injection tests)."""
    cur = frame or ctx.load(row)
    if cur is None:
        return 'missing file', []
    img, g = cur
    mask = ctx.mask(g.shape)
    nbrs = []
    for label, r in (('previous', prev_row), ('next', next_row)):
        if r is not None:
            v = ctx.load(r)
            if v is not None:
                nbrs.append((label, r, v))
    if not nbrs:
        return 'no neighbours', []
    d, scales = detect.new_light(g, [v[1] for _, _, v in nbrs], ctx.mask_idx)
    if d is None:
        return scales, []
    sigma = detect.robust_sigma(d, ctx.mask_idx)
    dark = detect.dark_patches(d, mask, sigma)
    streaks, info = detect.detect(d, mask, sigma)
    if streaks is None:
        return f'skipped: {info}', []
    if not streaks:
        return 'ok', []

    # what's new in each neighbour relative to this frame: the continuation
    # of a satellite or aircraft track shows up there
    nb_diffs = []
    for (label, r, v), s in zip(nbrs, scales):
        dn = v[1] * s - g
        nb_diffs.append((label, dn, detect.robust_sigma(dn, ctx.mask_idx)))
    ref_img = numpy.maximum.reduce([v[0] for _, _, v in nbrs])
    plane_pairs = parallel_pairs(streaks)
    when = frame_end(row)
    mid_time = when - timedelta(seconds=float(row['exposure']) / 2)
    sra, sdec = astro.sun_radec(mid_time)
    sun_alt = round(math.degrees(float(astro.radec_to_altaz(sra, sdec, mid_time, ctx.lat, ctx.lon)[0])), 1)
    moon_alt, moon_az, moon_phase = moon_altaz(ctx, mid_time)
    from .lens import altaz_to_vec
    moon_vec = altaz_to_vec(moon_alt, moon_az)
    active = showers.active(mid_time.date())

    out = []
    for i, s in enumerate(sorted(streaks, key=lambda s: -s['len'])[:20]):
        f = detect.measure(d, img, ref_img, s, sigma)
        v1, v2 = _vecs(ctx, s)
        alt_mid, az_mid = ctx.lens.to_altaz(*((s['p1'] + s['p2']) / 2))
        f['length_deg'] = round(math.degrees(float(angle_between(v1, v2))), 1)
        f['alt_mid_deg'] = round(math.degrees(float(alt_mid)), 1)
        f['az_mid_deg'] = round(math.degrees(float(az_mid)), 1)
        mid_vec = ctx.lens.to_vec(*((s['p1'] + s['p2']) / 2))
        f['moon_sep_deg'] = round(math.degrees(float(angle_between(mid_vec, moon_vec))), 1) if moon_alt > 0 else 180.0
        f['moonmode'] = bool(row['moonmode'])
        f['indi_detections'] = row['detections']
        f['sigma'] = round(sigma, 2)
        f['dark_near'] = round(detect.dark_near(dark, mask, s['p1'], s['p2'], WET_RADIUS_PX), 1)
        f['own_light'] = round(detect.own_light(g, d, s['p1'], s['p2']), 2)
        f['flashes_beyond'] = sum(
            detect.flash_train(d, sigma, p) for p in extension_points(ctx, s, mask, FLASH_EXT_DEG).values())
        f['rules'] = RULES
        f['sun_alt_deg'] = sun_alt
        f['edge_px'] = edge_px(ctx, s)
        sh = showers.associate(v1, v2, mid_time, ctx.lat, ctx.lon, active)
        f['shower'] = sh['code'] if sh else None
        f['shower_off_deg'] = sh['off_deg'] if sh else None

        # a named satellite first: it is the most specific explanation (and
        # labels what the continuation test would only call moving)
        cls = reason = None
        if use_sats:
            m = ctx.sats.match(v1, v2, when, float(row['exposure']))
            if m:
                cls, reason = 'satellite', f'{m[0]} (off {m[1]} deg)'
        cont_reason, f['cont'] = continuation(ctx, s, mask, nb_diffs)
        if not cls and cont_reason:
            cls, reason = 'moving', cont_reason
        if not cls and i in plane_pairs:
            cls, reason = 'aircraft', 'parallel companion streak (navigation lights)'
        if not cls:
            cls, reason = shape_veto(f)
        if not cls and f['dark_near'] >= WET_DARK_MIN:
            cls, reason = 'wet', f'raindrops on the dome or drifting cloud ({f["dark_near"]} per mille went dark nearby)'
        if not cls and f['own_light'] < OWN_LIGHT_MIN:
            cls, reason = 'wet', f'a dark patch that went away, not a light ({f["own_light"]})'
        conf, spect = score(f)
        if cls:
            conf = 0
        else:
            cls = 'meteor' if conf >= METEOR_CONF else 'possible' if conf >= POSSIBLE_CONF else 'junk'
            reason = ''
            if cls == 'meteor' and sun_alt > TWILIGHT_SUN_ALT:
                cls, reason = 'possible', f'twilight (sun {sun_alt} deg)'
            # with a frame missing on one side, half the continuation and
            # wet-dome evidence is missing too (2026-12-02 23:14:16, a glint
            # in a raindrop before a 3-minute gap)
            if cls == 'meteor' and len(nbrs) < 2:
                cls, reason = 'possible', f'no {"next" if nbrs[0][0] == "previous" else "previous"} frame'
            # a showable meteor fades or flares along its trail; an even
            # streak is more likely a steady light (tentative: from labels
            # 2026-11-22, one even 15 deg streak vs two good meteors)
            if cls == 'meteor' and f['taper'] < EVEN_TAPER and f['flat_cv'] < EVEN_FLAT_CV:
                cls, reason = 'possible', f'even brightness (taper {f["taper"]}, cv {f["flat_cv"]})'
        out.append({'p1': s['p1'], 'p2': s['p2'], 'cls': cls, 'reason': reason, 'conf': conf,
                    'spectacle': spect, 'features': f})
    return 'ok', out


# --------------------------------------------------------------------------- output

def stretch(img):
    lo, hi = numpy.percentile(img, (1.0, 99.8))
    return numpy.clip((img.astype(numpy.float32) - lo) * (255.0 / max(hi - lo, 1.0)), 0, 255).astype(numpy.uint8)


def save_images(ctx, row, det, night_dir, n):
    img = ctx.load(row)[0]
    h, w = img.shape[:2]
    (x1, y1), (x2, y2) = det['p1'], det['p2']
    pad = 40
    bx1, bx2 = int(max(min(x1, x2) - pad, 0)), int(min(max(x1, x2) + pad, w))
    by1, by2 = int(max(min(y1, y2) - pad, 0)), int(min(max(y1, y2) + pad, h))
    stem = f'{Path(row["filename"]).stem}_{n}'
    crop = night_dir / f'{stem}_crop.jpg'
    cv2.imwrite(str(crop), stretch(img[by1:by2, bx1:bx2]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    marked = img.copy()
    colour = {'meteor': (0, 255, 255), 'possible': (0, 200, 255)}.get(det['cls'], (128, 128, 128))
    m = 12
    for (cx, cy, sx, sy) in ((bx1, by1, 1, 1), (bx2, by1, -1, 1), (bx1, by2, 1, -1), (bx2, by2, -1, -1)):
        cv2.line(marked, (cx, cy), (cx + sx * m, cy), colour, 2)
        cv2.line(marked, (cx, cy), (cx, cy + sy * m), colour, 2)
    mk = night_dir / f'{stem}_marked.jpg'
    cv2.imwrite(str(mk), cv2.resize(marked, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85])
    return str(crop), str(mk)


def record(ctx, db, row, status, dets, ms, nbrs):
    night = row['dayDate']
    db.execute('delete from detections where image_id = ?', (row['id'],))
    night_dir = HOME / night
    for n, det in enumerate(dets):
        crop = marked = None
        if det['cls'] in ('meteor', 'possible') or det['features']['length_deg'] >= 8:
            night_dir.mkdir(parents=True, exist_ok=True)
            crop, marked = save_images(ctx, row, det, night_dir, n)
        f = det['features']
        db.execute('insert into detections (image_id, night, frame_time, file, x1, y1, x2, y2, cls, reason, conf,'
                   ' spectacle, shower, features, crop, marked) values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                   (row['id'], night, frame_end(row).isoformat(), row['filename'],
                    float(det['p1'][0]), float(det['p1'][1]), float(det['p2'][0]), float(det['p2'][1]),
                    det['cls'], det['reason'], det['conf'], det['spectacle'], f.get('shower'),
                    json.dumps(f), crop, marked))
    db.execute('insert or replace into processed values (?,?,?,?,?,?)',
               (row['id'], night, frame_end(row).isoformat(), status, len(dets), ms))
    record_neighbours(db, row, nbrs)


def record_neighbours(db, row, nbrs):
    db.execute('insert or replace into scored_with values (?,?)', (row['id'], json.dumps(sorted(ids(nbrs)))))


def process(ctx, db, rows, start=0, stop=None, verbose=False):
    """Process rows[start:stop]; neighbours come from all of rows."""
    counts = {}
    for i in range(start, len(rows) if stop is None else stop):
        row, nbrs = rows[i], neighbours(rows, i)
        t0 = time.monotonic()
        status, dets = analyse(ctx, row, *nbrs)
        record(ctx, db, row, status, dets, int((time.monotonic() - t0) * 1000), nbrs)
        tally(counts, row, dets, verbose)
        db.commit()     # per frame, so the write lock is never held for long
    return counts


def tally(counts, row, dets, verbose=False):
    for d in dets:
        counts[d['cls']] = counts.get(d['cls'], 0) + 1
        if verbose or d['cls'] in ('meteor', 'possible'):
            logger.info('%s %s conf %d spectacle %d %s %s', row['createDate'][:19], d['cls'], d['conf'],
                        d['spectacle'], d['reason'], json.dumps(d['features']))


# --------------------------------------------------------------------------- commands

def cmd_run(args):
    """New frames since the last run. The newest frame waits for its next
    neighbour, so a meteor in it is found on the following run."""
    ctx = Context()
    db = open_db()
    last = db.execute('select max(image_id) from processed').fetchone()[0] or 0
    if last:
        # the last processed frame comes along as the first one's previous
        # neighbour
        rows = frame_rows('id >= ?', (last,), order='id')
        start = 1 if rows and rows[0]['id'] == last else 0
    else:
        rows = frame_rows('1 = 1', order='id')[-args.limit:]  # first run: don't trawl the archive
        start = 0
    # the newest frame is held back until its successor exists
    if len(rows) - 1 <= start:
        logger.info('run: no new frames')
        new = False
    else:
        counts = process(ctx, db, rows, start, len(rows) - 1, args.verbose)
        for night in sorted({r['dayDate'] for r in rows[start:-1]}):
            link_tracks(db, night, ctx.lens)
        logger.info('run: %d frames, %s', len(rows) - 1 - start, counts)
        new = True
    n_late, counts = late(ctx, db)
    if n_late:
        logger.info('re-scored %d frames whose neighbours arrived late, %s', n_late, counts)
    n = recheck(ctx, db)
    if n:
        logger.info('rechecked %d frames scored under older rules', n)
    relinked = relink(ctx, db)
    if relinked:
        logger.info('relinked under track rules %d: %d more on a track', TRACK_RULES, relinked)
    if new or n_late or n or relinked:
        logger.info('published %d meteors', publish(ctx, db, HOME))


def late(ctx, db, limit=LATE_FRAMES):
    """Re-score frames that got a neighbour after they were scored, and redo
    those nights' track links. Frames scored before neighbours were recorded
    had the ones next to them by id. -> (frames re-scored, counts)."""
    newest = db.execute('select max(night) from processed').fetchone()[0]
    if not newest:
        return 0, {}
    since = (datetime.fromisoformat(newest) - timedelta(days=LATE_NIGHTS - 1)).date().isoformat()
    scored = dict(db.execute('select p.image_id, s.neighbours from processed p left join scored_with s'
                             ' on s.image_id = p.image_id where p.night >= ?', (since,)))
    rows = frame_rows('dayDate >= ?', (since,))
    arrival = sorted(rows, key=lambda r: r['id'])
    first = {r['id']: ids(neighbours(arrival, i)) for i, r in enumerate(arrival)}
    todo = []
    for i, row in enumerate(rows):
        if row['id'] in scored:
            had = scored[row['id']]
            nbrs = neighbours(rows, i)
            if ids(nbrs) - (first[row['id']] if had is None else set(json.loads(had))):
                todo.append((row, nbrs))
    redone, counts = set(), {}
    todo = todo[-limit:]
    for row, nbrs in todo:
        t0 = time.monotonic()
        status, dets = analyse(ctx, row, *nbrs)
        if status in ('missing file', 'no neighbours'):
            record_neighbours(db, row, nbrs)    # files gone: keep the first result
        else:
            record(ctx, db, row, status, dets, int((time.monotonic() - t0) * 1000), nbrs)
            redone.add(row['dayDate'])
            tally(counts, row, dets)
        db.commit()
    for night in sorted(redone):
        link_tracks(db, night, ctx.lens)
    return len(todo), counts


def cmd_night(args):
    ctx = Context()
    db = open_db()
    rows = frame_rows('dayDate = ?', (args.night,))
    if not rows:
        raise SystemExit(f'no night frames for dayDate {args.night}')
    if not args.force:
        done = {r[0] for r in db.execute('select image_id from processed where night = ?', (args.night,))}
        if done and len(done) >= len(rows) - 1:
            raise SystemExit(f'{args.night} already processed ({len(done)} frames); use --force')
    t0 = time.monotonic()
    counts = process(ctx, db, rows, verbose=args.verbose)
    logger.info('night %s: %d frames in %.0f s: %s', args.night, len(rows), time.monotonic() - t0, counts)
    logger.info('night %s: %d on a track across frames', args.night, link_tracks(db, args.night, ctx.lens))
    logger.info('published %d meteors', publish(ctx, db, HOME))
    cmd_report(argparse.Namespace(night=args.night, top=args.top))


def cmd_frame(args):
    ctx = Context()
    found = with_neighbours(args.image_id)
    if found is None:
        raise SystemExit('no such night frame')
    status, dets = analyse(ctx, *found)
    print(status)
    for d in dets:
        print(d['cls'], d['conf'], d['spectacle'], d['reason'], [round(float(v)) for v in (*d['p1'], *d['p2'])])
        print('   ', json.dumps(d['features']))


def recheck(ctx, db, limit=RECHECK_FRAMES):
    """Re-analyse frames with a meteor or possible (or a streak a relaxed
    veto removed) from the last PUBLISH_NIGHTS nights that were scored under older RULES, newest first,
    then redo those nights' track links, so a new veto reaches results
    already published. A frame whose file or neighbours have gone keeps its
    old result; one older than RECHECK_SATS_DAYS keeps its first pass's
    satellite verdict. -> frames re-analysed."""
    nights = [r[0] for r in db.execute('select distinct night from processed order by night desc limit ?',
                                       (PUBLISH_NIGHTS,))]
    if not nights:
        return 0
    marks = ','.join('?' * len(nights))
    image_ids = [r[0] for r in db.execute(
        # and streaks the noise veto removed (RULES 2 relaxed it) or that a
        # recheck classed satellite with stale orbits (RULES 3)
        f"select distinct image_id from detections where (cls in ('meteor', 'possible') "
        f"or reason like 'sky changing all over%' "
        f"or (cls = 'satellite' and json_extract(features, '$.rules') is not null)) and night in ({marks}) "
        "and coalesce(json_extract(features, '$.rules'), 0) < ? order by image_id desc limit ?",
        (*nights, RULES, limit))]
    redone, n = set(), 0
    for image_id in image_ids:
        found = with_neighbours(image_id)
        if found is None:
            continue
        row, *nbrs = found
        t0 = time.monotonic()
        recent = datetime.now(timezone.utc) - frame_end(row) < timedelta(days=RECHECK_SATS_DAYS)
        status, dets = analyse(ctx, row, *nbrs, use_sats=recent)
        if status != 'ok':
            continue
        if not recent:
            # keep the first pass's satellite matches, made with that night's orbits
            sats = db.execute("select x1, y1, x2, y2, reason from detections where image_id = ? and "
                              "cls = 'satellite' and json_extract(features, '$.rules') is null",
                              (image_id,)).fetchall()
            for d in dets:
                for x1, y1, x2, y2, reason in sats:
                    if d['cls'] != 'satellite' and _matches(d, (x1, y1), (x2, y2)):
                        d.update(cls='satellite', reason=reason, conf=0)
        record(ctx, db, row, status, dets, int((time.monotonic() - t0) * 1000), nbrs)
        db.commit()
        redone.add(row['dayDate'])
        n += 1
    for night in sorted(redone):
        link_tracks(db, night, ctx.lens)
    return n


def relink(ctx, db):
    """Once per TRACK_RULES (kept in the database's user_version), redo the
    track links of the last PUBLISH_NIGHTS nights. -> detections newly linked."""
    if db.execute('pragma user_version').fetchone()[0] >= TRACK_RULES:
        return 0
    nights = [r[0] for r in db.execute('select distinct night from processed order by night desc limit ?',
                                       (PUBLISH_NIGHTS,))]
    if ctx.lens is None:
        # no frame loaded this run: the mask is the frames' size
        ctx.mask(cv2.imread(ctx.cfg['DETECT_MASK'], cv2.IMREAD_GRAYSCALE).shape)
    n = sum(link_tracks(db, night, ctx.lens) for night in nights)
    db.execute(f'pragma user_version = {int(TRACK_RULES)}')
    db.commit()
    return n


def cmd_recheck(args):
    ctx = Context()
    db = open_db()
    total = 0
    while True:
        n = recheck(ctx, db)
        if not n:
            break
        total += n
    logger.info('rechecked %d frames', total)
    logger.info('published %d meteors', publish(ctx, db, HOME))


def cmd_publish(args):
    logger.info('published %d meteors', publish(Context(), open_db(), HOME))


def cmd_report(args):
    db = open_db()
    where, params = ('where night = ?', (args.night,)) if args.night else ('', ())
    print('frames processed:', dict(db.execute(
        f'select status, count(*) from processed {where} group by status', params).fetchall()))
    print('detections by class:', dict(db.execute(
        f'select cls, count(*) from detections {where} group by cls', params).fetchall()))
    q = (f'select frame_time, cls, conf, spectacle, shower, reason, features, crop from detections '
         f'{where + " and" if where else "where"} cls in ("meteor","possible") order by conf desc, spectacle desc '
         f'limit ?')
    for t, cls, conf, sp, sh, reason, feats, crop in db.execute(q, (*params, args.top)):
        f = json.loads(feats)
        print(f'{t[:19]} {cls:8s} conf {conf:3d} spect {sp:3d} {sh or "-":4s} len {f["length_deg"]:5.1f}d '
              f'snr {f["peak_snr"]:5.1f} taper {f["taper"]:.2f} dashed {f["dashed"]:.2f} alt {f["alt_mid_deg"]:4.0f} {crop}')


def new_light_for(ctx, row):
    """The new-light difference image for a stored frame (as in analyse)."""
    refs = []
    for r in with_neighbours(row['id'])[1:]:
        v = None if r is None else ctx.load(r)
        if v is not None:
            refs.append(v[1])
    cur = ctx.load(row)
    if cur is None or not refs:
        return None
    ctx.mask(cur[1].shape)
    d, _ = detect.new_light(cur[1], refs, ctx.mask_idx)
    return d


def ml_crop(d, p1, p2, pad=10):
    """A crop in the form GMN's RMS MLFilter feeds its model: background-
    subtracted light around the detection, padded 10 px, made square with
    black fill, 8-bit greyscale."""
    h, w = d.shape
    x1, x2 = int(max(min(p1[0], p2[0]) - pad, 0)), int(min(max(p1[0], p2[0]) + pad + 1, w))
    y1, y2 = int(max(min(p1[1], p2[1]) - pad, 0)), int(min(max(p1[1], p2[1]) + pad + 1, h))
    c = numpy.clip(d[y1:y2, x1:x2], 0, 255).astype(numpy.uint8)
    side = max(c.shape)
    sq = numpy.zeros((side, side), numpy.uint8)
    oy, ox = (side - c.shape[0]) // 2, (side - c.shape[1]) // 2
    sq[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
    return sq


def cmd_mlcrops(args):
    """Write GMN-style crops (new light) for a night's detections into
    OUTDIR/<class>/<detection id>.png, for testing external classifiers."""
    ctx = Context()
    db = open_db()
    out = Path(args.outdir)
    q = 'select id, image_id, x1, y1, x2, y2, cls from detections where night = ?'
    params = [args.night]
    if args.cls:
        q += f' and cls in ({",".join("?" * len(args.cls))})'
        params += args.cls
    rows = {r['id']: r for r in frame_rows('dayDate = ?', (args.night,))}
    n = 0
    for did, image_id, x1, y1, x2, y2, cls in db.execute(q, params).fetchall():
        row = rows.get(image_id)
        if row is None:
            continue
        d = new_light_for(ctx, row)
        if d is None:
            continue
        (out / cls).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / cls / f'{did}.png'), ml_crop(d, numpy.array([x1, y1]), numpy.array([x2, y2])))
        n += 1
    print(f'{n} crops in {out}')


def cmd_inject(args):
    """Recall test: add synthetic meteors (single frame, faded ends) and
    satellites (continuing into the next frame) to real frames, and count
    what the pipeline finds and how it classes them. Each meteor takes a
    real brightness profile along its trail (rows of PROFILES, peak 1;
    tools/nsucp_eval.py extracts them from NightSkyUCP), or with --synthetic
    the old smooth rise and fade."""
    ctx = Context()
    profiles = None if args.synthetic else numpy.load(args.profiles)
    rows = frame_rows('dayDate = ?', (args.night,))
    rng = random.Random(args.seed)
    triples = [(rows[i - 1], rows[i], rows[i + 1]) for i in range(1, len(rows) - 1)
               if adjacent(rows[i - 1], rows[i]) and adjacent(rows[i], rows[i + 1])]
    sample = rng.sample(triples, min(args.n, len(triples)))
    amps = [4, 6, 10, 15, 25, 50]
    results = {}
    reasons = {}
    for k, (pr, row, nx) in enumerate(sample):
        base = ctx.load(row)
        if base is None or ctx.load(pr) is None or ctx.load(nx) is None:
            continue
        mask = ctx.mask(base[1].shape)
        kind = 'satellite' if k % 4 == 3 else 'meteor'
        amp = amps[k % len(amps)]
        ys, xs = numpy.nonzero(mask)
        j = rng.randrange(len(xs))
        x0, y0 = float(xs[j]), float(ys[j])
        ang = rng.uniform(0, math.pi)
        length = rng.uniform(25, 160)
        x1, y1 = x0 + math.cos(ang) * length, y0 + math.sin(ang) * length
        shape = None
        if kind == 'meteor':
            shape = _synthetic_shape() if profiles is None else profiles[rng.randrange(len(profiles))]
            if rng.random() < 0.5:
                shape = shape[::-1]
        img = _inject(base[0], (x0, y0), (x1, y1), amp, shape)
        frame = (img, detect.gray(img))
        if kind == 'satellite':
            # the next frame carries on along the same line
            nimg = _inject(ctx.load(nx)[0], (x1, y1), (x1 + (x1 - x0), y1 + (y1 - y0)), amp, None)
            ctx._cache[nx['id']] = (nimg, detect.gray(nimg))
        status, dets = analyse(ctx, row, pr, nx, use_sats=False, frame=frame)
        ctx._cache.pop(nx['id'], None)
        ctx._cache.pop(row['id'], None)
        hit = None
        for d in dets:
            if _matches(d, (x0, y0), (x1, y1)):
                hit = d
                break
        key = (kind, amp)
        r = results.setdefault(key, {'n': 0, 'found': 0, 'meteor': 0, 'possible': 0, 'vetoed': 0, 'skipped': 0})
        r['n'] += 1
        if status != 'ok':
            r['skipped'] += 1
        if hit:
            r['found'] += 1
            if hit['cls'] in ('meteor', 'possible'):
                r[hit['cls']] += 1
            elif hit['cls'] in ('moving', 'aircraft', 'satellite', 'cloud', 'wet'):
                r['vetoed'] += 1
                if kind == 'meteor':
                    why = hit['reason'].split('(')[0].strip()
                    reasons[why] = reasons.get(why, 0) + 1
                    if args.verbose:
                        f = hit['features']
                        print(f'vetoed {row["id"]} {row["createDate"]} amp {amp} at ({x0:.0f},{y0:.0f}) len {length:.0f}: '
                              f'{hit["reason"]} activity {f["local_activity"]} side {f["side_ratio"]} sigma {f["sigma"]}')
    print('kind      amp  n  found  meteor possible vetoed skipped')
    for (kind, amp), r in sorted(results.items()):
        print(f'{kind:9s} {amp:3d} {r["n"]:3d} {r["found"]:5d} {r["meteor"]:7d} {r["possible"]:8d} '
              f'{r["vetoed"]:6d} {r["skipped"]:7d}')
    print('meteors wrongly vetoed:', reasons)


def _synthetic_shape(n=64):
    """Brightens then fades, peak 60 % along, ends near zero."""
    t = numpy.linspace(0, 1, n)
    phase = numpy.where(t < 0.6, t / 0.6 * 0.5, 0.5 + (t - 0.6) / 0.4 * 0.5)
    return numpy.sin(numpy.pi * phase) ** 1.5


def _inject(img, p1, p2, amp, shape):
    """Draw a soft line of peak `amp` (8-bit DN) from p1 to p2 with brightness
    `shape` along it (peak 1), or even brightness (a satellite) if None."""
    out = img.astype(numpy.float32)
    n = int(math.hypot(p2[0] - p1[0], p2[1] - p1[1])) * 3
    h, w = img.shape[:2]
    for i in range(n):
        t = i / max(n - 1, 1)
        b = 1.0 if shape is None else float(numpy.interp(t, numpy.linspace(0, 1, len(shape)), shape))
        x = p1[0] + t * (p2[0] - p1[0])
        y = p1[1] + t * (p2[1] - p1[1])
        xi, yi = int(x), int(y)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                xx, yy = xi + dx, yi + dy
                if 0 <= xx < w and 0 <= yy < h:
                    wgt = math.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * 0.8 ** 2)) / 3.0
                    out[yy, xx] += amp * b * wgt * numpy.array([0.9, 1.0, 0.85], numpy.float32)
    return numpy.clip(out, 0, 255).astype(numpy.uint8)


def _matches(det, p1, p2, tol=8.0):
    a = numpy.array(p1)
    b = numpy.array(p2)
    d = (b - a) / numpy.linalg.norm(b - a)
    for p in (det['p1'], det['p2']):
        off = p - a
        if abs(off[0] * -d[1] + off[1] * d[0]) > tol:
            return False
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(prog='allsky_meteors')
    ap.add_argument('-v', '--verbose', action='store_true')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('run')
    p.add_argument('--limit', type=int, default=400, help='frames on the very first run')
    p = sub.add_parser('night')
    p.add_argument('night')
    p.add_argument('--force', action='store_true')
    p.add_argument('--top', type=int, default=25)
    p = sub.add_parser('frame')
    p.add_argument('image_id', type=int)
    sub.add_parser('publish', help='rewrite public/ (meteors.json and images) from the results')
    sub.add_parser('recheck', help='re-analyse recent candidates scored under older rules (run does some each pass)')
    p = sub.add_parser('report')
    p.add_argument('night', nargs='?')
    p.add_argument('--top', type=int, default=25)
    p = sub.add_parser('mlcrops')
    p.add_argument('night')
    p.add_argument('outdir')
    p.add_argument('--cls', nargs='*')
    p = sub.add_parser('inject')
    p.add_argument('night')
    p.add_argument('--n', type=int, default=300)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--profiles', default=str(PROFILES), help='real meteor brightness profiles (.npy, rows peak 1)')
    p.add_argument('--synthetic', action='store_true', help='synthetic meteor shape instead of real profiles')
    p.add_argument('--verbose', action='store_true', help='list each wrongly vetoed meteor')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    {'run': cmd_run, 'night': cmd_night, 'frame': cmd_frame, 'report': cmd_report, 'inject': cmd_inject,
     'mlcrops': cmd_mlcrops, 'publish': cmd_publish, 'recheck': cmd_recheck}[args.cmd](args)


if __name__ == '__main__':
    main()
