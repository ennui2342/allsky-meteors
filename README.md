# allsky-meteors

Finds and scores meteors in the saved night frames of an
[indi-allsky](https://github.com/aaronwmorris/indi-allsky) camera, aiming to
surface the good-looking ones (for a web page, alerts) rather than count
every meteor.

For each night frame, with the frames before and after it:

1. **New light:** the frame minus the brighter of its neighbours (scaled to
   match), so stars, glow and anything steady cancel.
2. **Streaks:** thresholded fragments merged along common lines.
3. **Vetoes**, the first that applies:
   - **satellite:** a catalogued satellite's predicted path during the
     exposure runs along the streak (both ends within 0.75 deg);
   - **moving:** the streak continues into a neighbouring frame, or lines up
     with a streak in another frame within 40 s, or touches the end of a
     vetoed streak in its own frame, or follows on from one along its path,
     in another frame or its own (satellites, aircraft);
   - **aircraft:** strobe beads, ripple, red/green lights, dashes, a
     parallel companion streak, or a row of separate flashes carrying on
     beyond the streak's ends;
   - **cloud:** the sky changing around the streak, or all over unless the
     streak is a long, thin, clean line (cloud dims a meteor but doesn't
     distort it), or glow beside it;
   - **wet:** raindrops on the dome. Drops shift between frames and leave
     drop-shaped dark patches in the new light, and glints in them look like
     short meteors; the streak is vetoed when enough of the sky within about
     25 deg of it went dark that way (drifting moonlit cloud does it too), or when it isn't
     brighter than the sky beside it in its own frame (a drop's dark patch
     that went away for one frame);
4. **Score:** what's left is scored 0-100 on taper, thinness, SNR and a
   shower radiant, with penalties for strobe ripple, side glow, breaks, width,
   Moon glare and the mask edge. The classes are `meteor` (>= 65), `possible`
   (>= 45) and `junk`. Twilight and evenly bright streaks, and streaks in a
   frame without a neighbour on both sides, are capped at `possible`.

Results go to `meteors.sqlite`, with a crop and a marked frame per candidate
under `$ALLSKY_METEORS_HOME/YYYY-MM-DD/`.

After every pass, `$ALLSKY_METEORS_HOME/public/` is rewritten for a web page to
serve as-is: `meteors.json` (the last 30 nights: frames looked at and meteors
per night, and each meteor's time, shower, position and length) and a crop
and a marked frame for each meteor. Only the `meteor` class goes out; the
database, possibles and vetoed streaks stay private.

When the rules change in a way that should reach results already published,
`RULES` in `scorer.py` goes up by one: each `run` then re-analyses up to 60
frames with a meteor or possible from the last 30 nights scored under older
rules (newest first, while their files last) and redoes those nights' track
links, until none are left. `recheck` does them all at once.

A change to the track-linking rules alone bumps `TRACK_RULES` instead: the next
`run` redoes the track links of the last 30 nights once (kept in the
database's `user_version`). Nothing is re-analysed, so it is safe after the
camera or its mask has moved.

Frames that reach a SyncAPI receiver late (an outage, then indi-allsky's
`upload_sync.py`, which sends the newest first) need nothing done by hand.
Neighbours are found by the time a frame was taken, not by id, and each `run`
re-scores frames of the last 8 nights that got a neighbour after they were
scored, up to 400 a pass.

## Commands

```
python -m allsky_meteors.scorer run                    new frames since the last run (default)
python -m allsky_meteors.scorer night 2026-11-22 [--force]
python -m allsky_meteors.scorer frame IMAGE_ID         one frame, verbose
python -m allsky_meteors.scorer report [NIGHT]
python -m allsky_meteors.scorer publish               rewrite public/ on its own
python -m allsky_meteors.scorer recheck               re-analyse candidates scored under older rules
python -m allsky_meteors.scorer inject NIGHT [--n 240] [--synthetic] [--verbose]   recall test
```

## Running

**On a SyncAPI receiver (container, the usual way).** The image
`ghcr.io/ennui2342/allsky-meteors:<version>` runs one `run` pass and exits;
schedule it every 10 minutes, one at a time. CI builds a new `1.YYYYMMDD.RUN`
tag on every push to `main`, and every Wednesday at 12:35 UK time rebuilds the same
code without the layer cache to pick up current Debian security fixes. It reads:

| | |
|---|---|
| `INDI_DB` | `mysql://USER@HOST:3306/DATABASE`, the receiver's database (read-only access is enough) |
| `INDI_DB_PASSWORD` | its password |
| `ALLSKY_METEORS_CONFIG` | a JSON file of camera settings, the keys as in indi-allsky's config: `LOCATION_LATITUDE`, `LOCATION_LONGITUDE`, `LOCATION_ELEVATION`, `IMAGE_FOLDER`, `DETECT_MASK` (path to the mask PNG), `IMAGE_FLIP_V`, `IMAGE_FLIP_H`, `LENS_AZIMUTH`, `VIRTUALSKY` (`IMAGE_CIRCLE_DIAMETER`, `OFFSET_X`, `OFFSET_Y`) |
| `ALLSKY_METEORS_HOME` | a writable directory for results and the TLE cache |
| `TZ` | the receiver's time zone: SyncAPI stores frame times in the receiver's local time |

Orbits come from indi-allsky's `tle_data` table if it has any. Otherwise they
come from Celestrak's active group as OMM CSV (gzip), refreshed once a day, with
at most one request per 3 h whatever happens and no redirect following
([usage policy](https://celestrak.org/usage-policy.php)). A failed download
logs a warning and waits for the next window; the scorer keeps the cached
orbits. After a day of failures (no good download for 48 h, or 24 h with no
cache at all) every run logs an error starting `CELESTRAK_STALE:`, for log
alerting to pick up. Recovery needs no action.

**On the camera's Pi.** Use indi-allsky's own virtualenv, which has
everything needed; config and TLEs come from its sqlite database:

```
scp -r allsky_meteors data install.sh PI:allsky-meteors-src/
PI$ cd allsky-meteors-src && ~/indi-allsky/virtualenv/indi-allsky/bin/python -m allsky_meteors.scorer night 2026-11-22
PI$ ./install.sh install     # or as a 10-minute user timer
```

## Evaluation tools

These need numpy, opencv, scipy and, for GMN, `ai-edge-litert`.

- `tools/nsucp_eval.py`: the single-frame rules (and optionally GMN's CNN) on
  the NightSkyUCP dataset; it also extracts real meteor brightness profiles.
- `tools/gmn_score.py`: the Global Meteor Network's RMS meteor/artefact CNN on
  crops written by `scorer mlcrops`.
- `tools/sat_accuracy.py`: how closely a night's streaks fit predicted
  satellite paths, at the true time and with the clock shifted (chance
  matches). It is the basis for the 0.75 deg match tolerance.
- `tools/track_chance.py`: how often each track-linking rule links a streak
  to unrelated streaks from other times (chance), and which candidates each
  rule links at the true time.

## Data

- `data/nsucp_profiles.npy`: real meteor brightness profiles, derived from
  NightSkyUCP (CC BY-NC-SA 4.0; see `data/README.md`).
- `data/labels.csv`: hand labels of candidates.

## Licence

Code: MIT (`LICENSE`). `data/nsucp_profiles.npy`: CC BY-NC-SA 4.0, as the
dataset it comes from (`data/README.md`).

Written with AI assistance (Claude Code).
