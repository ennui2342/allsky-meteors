"""Known-satellite veto: was a sunlit satellite crossing along this streak
during the exposure?

Orbits come from indi-allsky's own `tle_data` table (Celestrak groups it
refreshes every few hours: ~10,800 satellites, including Starlink), or, where
that is empty (a SyncAPI receiver doesn't fetch TLEs), straight from
Celestrak's active group as OMM CSV, cached for a day under the results
directory. Every satellite is propagated at once with sgp4's vectorised
SatrecArray over the exposure window; TEME -> Earth-fixed uses sidereal time
only (no polar motion or nutation, ~0.05 deg).

Fetching follows Celestrak's usage policy (celestrak.org/usage-policy.php):
at most one request per RETRY_HOURS whatever happens, gzip, no quiet redirect
following. A failed fetch is logged as a warning and simply waits for the next
window; the scorer carries on with the cached orbits. Only when there has been
no successful download for STALE_ALERT_HOURS does it log an error,
CELESTRAK_STALE, on every run, for the cluster's Loki rules to alert on.
"""

import gzip
import logging
import math
import time
import urllib.error
import urllib.request
from datetime import timedelta
from pathlib import Path

import numpy
from sgp4 import omm
from sgp4.api import Satrec, SatrecArray

from . import astro, db

logger = logging.getLogger(__name__)

EARTH_RADIUS_KM = 6378.137
WGS84_F = 1 / 298.257223563
# both streak ends within this of the satellite's path: on 2026-11-29 every
# streak that matched within 1.5 deg matched within 0.5 deg bar one, while with
# the clock shifted 10 min (chance matches) 0 of 220 streaks came within 0.5
# deg and 7 within 1.5 deg (tools/sat_accuracy.py). But 0.5 deg is under 3 px
# (0.18 deg/px mid-sky; the lens solve's rms is 2 px), so real satellites sit
# on the edge: Yaogan-40 03 (2026-11-23 05:54:41) fits at 0.32-0.60 deg
# depending on the TLE epoch, and was missed with the TLEs of 2026-12-01.
# 0.75 deg keeps it, for a chance veto of roughly 1% of real meteors
# (interpolating the shifted-clock counts), which the precision goal accepts.
MATCH_DEG = 0.75
OVERLAP_DEG = 3.0    # slack along the path (timestamp and download jitter)
CELESTRAK_URL = 'https://celestrak.org/NORAD/elements/gp.php?GROUP=active&FORMAT=csv'
CACHE_HOURS = 24     # Celestrak updates every 2 h; a day old is plenty for this
RETRY_HOURS = 3      # at most one request per window, whatever happened last time
STALE_ALERT_HOURS = 48   # no good download for this long: a day of failed retries
USER_AGENT = 'allsky-meteors/1.0 (+https://github.com/ennui2342/allsky-meteors)'


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A moved URL is something to fix in the code, not to follow quietly."""
    def redirect_request(self, *args, **kwargs):
        return None


def _fetch():
    """(status, body text) from Celestrak, without following redirects."""
    req = urllib.request.Request(CELESTRAK_URL, headers={'User-Agent': USER_AGENT,
                                                          'Accept-Encoding': 'gzip'})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(req, timeout=60) as r:
            body = r.read()
            if r.headers.get('Content-Encoding') == 'gzip':
                body = gzip.decompress(body)
            return r.status, body.decode('utf-8', 'replace')
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:2000].decode('utf-8', 'replace')


def _celestrak(cache):
    """Satrecs and names from Celestrak's OMM CSV, via a file cached for a day."""
    cache = Path(cache)
    attempt = cache.with_suffix('.attempt')    # mtime: last request
    failing = cache.with_suffix('.failing')    # first failure since the last success (epoch), last error
    now = time.time()
    stale = not cache.exists() or now - cache.stat().st_mtime > CACHE_HOURS * 3600
    due = not attempt.exists() or now - attempt.stat().st_mtime > RETRY_HOURS * 3600
    if stale and due:
        cache.parent.mkdir(parents=True, exist_ok=True)
        attempt.touch()
        try:
            status, text = _fetch()
        except OSError as e:          # no answer at all (network, DNS, timeout)
            status, text = None, str(e)
        if status == 200 and text.startswith('OBJECT_NAME') and text.count('\n') > 100:
            cache.write_text(text)
            failing.unlink(missing_ok=True)
        else:
            what = f'HTTP {status}' if status else 'no answer'
            first = failing.read_text().split('\n')[0] if failing.exists() else f'{now:.0f}'
            failing.write_text(f'{first}\n{what}: {" ".join(text.split())[:300]}\n')
            logger.warning('Celestrak fetch failed (%s: %s); next try in %d h, using cached orbits',
                           what, ' '.join(text.split())[:300], RETRY_HOURS)
    # time since the last good download, or since the first failure if there never was one
    lines = failing.read_text().split('\n') if failing.exists() else []
    last_ok = cache.stat().st_mtime if cache.exists() else float(lines[0]) if lines else now
    # with no cache at all, a day of failures is already a day without the veto
    if now - last_ok > (STALE_ALERT_HOURS if cache.exists() else STALE_ALERT_HOURS - CACHE_HOURS) * 3600:
        last = lines[1] if len(lines) > 1 else 'no failure recorded'
        logger.error('CELESTRAK_STALE: no successful Celestrak download for %d h (last attempt: %s); '
                     'satellite veto using %s', (now - last_ok) / 3600, last,
                     'orbits that old' if cache.exists() else 'no orbits')
    if not cache.exists():
        return [], []
    names, sats = [], []
    with open(cache, newline='') as f:
        for fields in omm.parse_csv(f):
            sat = Satrec()
            try:
                omm.initialize(sat, fields)
            except Exception:  # malformed row
                continue
            names.append(fields['OBJECT_NAME'].strip())
            sats.append(sat)
    return names, sats


def load_tles(cache):
    try:
        rows = [(r['title'], r['line1'], r['line2']) for r in db.query('select title, line1, line2 from tle_data')]
    except Exception:  # no tle_data table
        rows = []
    names, sats, seen = [], [], set()
    for title, l1, l2 in rows:
        num = l1[2:7]
        if num in seen:
            continue
        seen.add(num)
        try:
            sats.append(Satrec.twoline2rv(l1, l2))
        except Exception:  # malformed TLE
            continue
        names.append(title.strip())
    if not rows:
        names, sats = _celestrak(cache)
    logger.info('loaded %d satellites', len(names))
    return names, SatrecArray(sats)


def _observer_ecef(lat_deg, lon_deg, h_km):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    e2 = WGS84_F * (2 - WGS84_F)
    n = EARTH_RADIUS_KM / math.sqrt(1 - e2 * math.sin(lat) ** 2)
    return numpy.array([(n + h_km) * math.cos(lat) * math.cos(lon),
                        (n + h_km) * math.cos(lat) * math.sin(lon),
                        (n * (1 - e2) + h_km) * math.sin(lat)])


class SatelliteVeto:
    def __init__(self, tle_cache, lat, lon, elevation_m):
        self.names, self.array = load_tles(tle_cache)
        self._last_window = self._last_tracks = None
        self.lat, self.lon = lat, lon
        self.obs = _observer_ecef(lat, lon, elevation_m / 1000.0)
        la, lo = math.radians(lat), math.radians(lon)
        self.enu = numpy.array([
            [-math.sin(lo), math.cos(lo), 0.0],
            [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
            [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)],
        ])

    def tracks(self, start, end, samples=8):
        """Directions (n_sat, samples, 3, ENU unit vectors) of satellites that
        are above the horizon and sunlit at some point in [start, end]; plus
        their indices."""
        times = [start + (end - start) * i / (samples - 1) for i in range(samples)]
        jd = numpy.array([astro.julian_date(t) for t in times])
        whole = numpy.floor(jd - 0.5) + 0.5
        err, r_teme, _ = self.array.sgp4(whole, jd - whole)
        ok = (err == 0).all(axis=1)
        dirs = numpy.empty_like(r_teme)
        for i, t in enumerate(times):
            g = astro.gmst_rad(t)
            rot = numpy.array([[math.cos(g), math.sin(g), 0], [-math.sin(g), math.cos(g), 0], [0, 0, 1]])
            r_ecef = r_teme[:, i, :] @ rot.T
            d = (r_ecef - self.obs) @ self.enu.T
            dirs[:, i, :] = d / numpy.linalg.norm(d, axis=1, keepdims=True)
        up = (dirs[:, :, 2] > 0).any(axis=1)
        # sunlit at any sample: outside Earth's cylindrical shadow. Not just at
        # mid-exposure: a satellite entering or leaving shadow during the frame
        # leaves a streak too, and the shadow-entry time is only as good as
        # the TLE's along-track error (the ISS at 2026-11-22 18:27:46 enters
        # shadow ~25 s after mid-exposure, so a TLE ~25 s out dropped it).
        sunlit = numpy.zeros(len(r_teme), dtype=bool)
        for i, t in enumerate(times):
            sun = astro.sun_vec_eq(t)
            r = r_teme[:, i, :]
            proj = r @ sun
            perp = numpy.linalg.norm(r - proj[:, None] * sun, axis=1)
            sunlit |= (proj > 0) | (perp > EARTH_RADIUS_KM)
        idx = numpy.nonzero(ok & up & sunlit)[0]
        return dirs[idx], idx

    def match(self, v1, v2, frame_end, exposure_s):
        """Best satellite whose path during the exposure runs along the streak
        from v1 to v2 (ENU unit vectors), as (name, max offset deg), or None."""
        start = frame_end - timedelta(seconds=exposure_s + 2.0)
        end = frame_end + timedelta(seconds=0.5)
        if self._last_window != (start, end):    # one propagation per frame, not per streak
            self._last_window, self._last_tracks = (start, end), self.tracks(start, end)
        dirs, idx = self._last_tracks
        if not len(idx):
            return None
        p0, p1 = dirs[:, 0, :], dirs[:, -1, :]
        normal = numpy.cross(p0, p1)
        span = numpy.linalg.norm(normal, axis=1)
        keep = span > math.sin(math.radians(0.2))   # moved at least 0.2 deg
        if not keep.any():
            return None
        p0, p1, normal, idx = p0[keep], p1[keep], normal[keep] / span[keep, None], idx[keep]
        arc = numpy.arctan2(numpy.linalg.norm(numpy.cross(p0, p1), axis=1), numpy.sum(p0 * p1, axis=1))
        offs, along = [], []
        for v in (v1, v2):
            offs.append(numpy.abs(numpy.degrees(numpy.arcsin(numpy.clip(normal @ v, -1, 1)))))
            along.append(numpy.degrees(numpy.arctan2(numpy.sum(normal * numpy.cross(p0, v), axis=1), p0 @ v)))
        off = numpy.maximum(*offs)
        lo, hi = numpy.minimum(*along), numpy.maximum(*along)
        arc_deg = numpy.degrees(arc)
        overlap = (hi > -OVERLAP_DEG) & (lo < arc_deg + OVERLAP_DEG)
        good = (off < MATCH_DEG) & overlap
        if not good.any():
            return None
        best = numpy.argmin(numpy.where(good, off, numpy.inf))
        return self.names[idx[best]], round(float(off[best]), 2)
