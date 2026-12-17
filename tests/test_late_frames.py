"""`run` when frames arrive out of order, with the image analysis stubbed."""
import argparse
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

tmp = tempfile.TemporaryDirectory()
os.environ['INDI_DB'] = str(Path(tmp.name) / 'indi.sqlite')
os.environ['ALLSKY_METEORS_HOME'] = str(Path(tmp.name) / 'home')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from allsky_meteors import scorer  # noqa: E402

START = datetime(2026, 12, 16, 22, 0)


class LateFrames(unittest.TestCase):
    def setUp(self):
        self.indi = sqlite3.connect(os.environ['INDI_DB'])
        self.indi.executescript('drop table if exists image; create table image (id integer primary key, filename,'
                                ' createDate, exposure, gain, moonmode, detections, dayDate, camera_id, night)')
        (scorer.HOME / 'meteors.sqlite').unlink(missing_ok=True)
        self.calls = []
        for name, value in (('Context', mock.Mock()), ('analyse', self.analyse), ('publish', mock.Mock(return_value=0)),
                            ('link_tracks', mock.Mock(return_value=0))):
            p = mock.patch.object(scorer, name, value)
            p.start()
            self.addCleanup(p.stop)

    def analyse(self, ctx, row, prev_row, next_row, use_sats=True):
        n = [r and int(r['filename']) for r in (prev_row, next_row)]
        self.calls.append((int(row['filename']), *n))
        return ('ok' if any(v is not None for v in n) else 'no neighbours'), []

    def arrive(self, *numbers):
        """Frames, by place in the night, 15 s apart."""
        for n in numbers:
            self.indi.execute('insert into image (filename, createDate, exposure, dayDate, camera_id, night)'
                              " values (?,?,13,'2026-12-16',1,1)", (str(n), str(START + timedelta(seconds=15 * n))))
        self.indi.commit()

    def run_once(self):
        self.calls.clear()
        scorer.cmd_run(argparse.Namespace(limit=400, verbose=False))
        return list(self.calls)

    def test_in_order(self):
        self.arrive(0, 1, 2, 3)
        self.assertEqual(self.run_once(), [(0, None, 1), (1, 0, 2), (2, 1, 3)])
        self.assertEqual(self.run_once(), [])
        self.arrive(4)
        self.assertEqual(self.run_once(), [(3, 2, 4)])

    def check_healed(self):
        """Everything but the held-back newest id ended up with both neighbours."""
        final = {}
        for _ in range(3):
            for n, p, x in self.run_once():
                final[n] = (p, x)
        self.assertEqual(self.run_once(), [])
        return final

    def test_resent_newest_first(self):
        self.arrive(0, 1, 2, 8, 9, 10)
        self.run_once()
        self.arrive(7, 6, 5, 4, 3, 11, 12)
        final = self.check_healed()
        for n in range(2, 9):
            self.assertEqual(final[n], (n - 1, n + 1))

    def test_already_scored_without_neighbours(self):
        """Frames an older version scored in order of arrival, not recorded."""
        self.arrive(0, 1, 2, 8, 9, 10, 7, 6, 5, 4, 3, 11, 12)
        db = scorer.open_db()
        db.execute('attach ? as indi', (os.environ['INDI_DB'],))
        db.execute("insert into processed select id, dayDate, createDate, 'ok', 0, 0 from indi.image where id < 13")
        db.commit()
        db.close()
        final = self.check_healed()
        # 10 had 9 before it, and 11 only came later
        self.assertEqual(final, {n: (n - 1, n + 1) for n in (2, 3, 4, 5, 6, 7, 8, 10, 11)})


if __name__ == '__main__':
    unittest.main()
