"""Public results for a web page: $ALLSKY_METEORS_HOME/public/ holds
meteors.json and, per meteor, a crop and a half-size marked frame. Only the
`meteor` class of the last PUBLISH_NIGHTS nights goes out; the database,
possibles and vetoed streaks stay private. Rewritten after every pass, so a
streak that a later pass reclasses (track linking) drops out on its own.

meteors.json:
    {"updated": ISO time,
     "nights": [{"night": "YYYY-MM-DD", "frames": n, "meteors": n}, ...],  newest first
     "meteors": [{"time": ISO, "night", "shower": code or null, "shower_name",
                  "length_deg", "alt_deg", "az_deg", "spectacle", "confidence",
                  "crop": path, "frame": path}, ...]}                     newest first
Image paths are relative to public/.
"""

import json
import logging
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy

from .showers import SHOWERS

logger = logging.getLogger(__name__)

PUBLISH_NIGHTS = 30    # as long as the receiver keeps its frames
CROP_MIN_PX = 160      # public crop: a square around the streak, at least this...
CROP_MAX_PX = 480      # ...and at most this, about twice the streak's length
SHOWER_NAMES = {s[0]: s[1] for s in SHOWERS}


def _stretch(img, sky_pct=5.0, gamma=0.5):
    """A gentle stretch for display: the frames are linear (no gamma), so a
    meteor on a dark sky needs lifting. Each colour's sky level (sky_pct) is
    taken off first, so town glow doesn't tint and wash out the crop."""
    x = img.astype(numpy.float32)
    x -= numpy.percentile(x.reshape(-1, x.shape[-1]), sky_pct, axis=0)
    hi = max(float(numpy.percentile(x, 99.95)), 1.0)
    return (255.0 * numpy.clip(x / hi, 0.0, 1.0) ** gamma).astype(numpy.uint8)


def _crop(img, x1, y1, x2, y2):
    h, w = img.shape[:2]
    side = int(min(max(2.0 * numpy.hypot(x2 - x1, y2 - y1), CROP_MIN_PX), CROP_MAX_PX, w, h))
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = int(min(max(cx - side / 2.0, 0), w - side))
    top = int(min(max(cy - side / 2.0, 0), h - side))
    return img[top:top + side, left:left + side]


def _write(path, data):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(data)
    os.chmod(tmp, 0o644)
    tmp.replace(path)


def publish(ctx, db, home):
    out = Path(home) / 'public'
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o755)
    nights = [r[0] for r in db.execute('select distinct night from processed order by night desc limit ?',
                                       (PUBLISH_NIGHTS,))]
    if not nights:
        return 0
    marks = ','.join('?' * len(nights))
    frames = dict(db.execute(f"select night, count(*) from processed where status = 'ok' and night in ({marks}) "
                             'group by night', nights).fetchall())
    rows = db.execute('select id, image_id, night, frame_time, file, x1, y1, x2, y2, conf, spectacle, shower, '
                      f"features, marked from detections where cls = 'meteor' and night in ({marks}) "
                      'order by frame_time desc', nights).fetchall()
    meteors, keep, count = [], set(), {}
    for (det_id, image_id, night, when, file, x1, y1, x2, y2, conf, spectacle, shower, features,
         marked) in rows:
        stem = f'{night}/{Path(file).stem}_{det_id}'
        crop, frame = f'{stem}.jpg', f'{stem}_frame.jpg'
        if not (out / crop).exists():
            loaded = ctx.load({'id': image_id, 'filename': file})
            if loaded is None:    # frame expired before it was published
                continue
            (out / night).mkdir(exist_ok=True)
            os.chmod(out / night, 0o755)
            ok, jpg = cv2.imencode('.jpg', _stretch(_crop(loaded[0], x1, y1, x2, y2), sky_pct=40.0, gamma=0.6),
                                   [cv2.IMWRITE_JPEG_QUALITY, 90])
            _write(out / crop, jpg.tobytes())
        if not (out / frame).exists() and marked and Path(marked).exists():
            img = cv2.imread(marked)
            ok, jpg = cv2.imencode('.jpg', _stretch(img), [cv2.IMWRITE_JPEG_QUALITY, 85])
            _write(out / frame, jpg.tobytes())
        f = json.loads(features)
        keep.update({crop, frame})
        count[night] = count.get(night, 0) + 1
        meteors.append({'time': when, 'night': night, 'shower': shower,
                        'shower_name': SHOWER_NAMES.get(shower), 'length_deg': f.get('length_deg'),
                        'alt_deg': round(f['alt_mid_deg']) if f.get('alt_mid_deg') is not None else None,
                        'az_deg': round(f['az_mid_deg']) if f.get('az_mid_deg') is not None else None,
                        'spectacle': spectacle, 'confidence': conf, 'crop': crop,
                        'frame': frame if (out / frame).exists() else None})
    doc = {'updated': datetime.now(timezone.utc).isoformat(timespec='seconds'),
           'nights': [{'night': n, 'frames': frames.get(n, 0), 'meteors': count.get(n, 0)} for n in nights],
           'meteors': meteors}
    _write(out / 'meteors.json', json.dumps(doc, indent=1).encode())
    # what is no longer published: reclassed streaks, nights past PUBLISH_NIGHTS
    for p in out.iterdir():
        if p.is_dir():
            for q in p.iterdir():
                if f'{p.name}/{q.name}' not in keep:
                    q.unlink()
            if not any(p.iterdir()):
                shutil.rmtree(p)
    return len(meteors)
