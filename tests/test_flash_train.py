"""detect.flash_train: a strobing aircraft's row of flashes beyond a streak's
end, against empty sky, a steady trail and scattered dots."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from allsky_meteors import detect  # noqa: E402

PATH = numpy.stack([numpy.arange(20.0, 180.0, 0.7), numpy.full(229, 60.0)], axis=1)


def sky(dots=()):
    img = numpy.zeros((120, 200), numpy.float32)
    for x, y in dots:
        img[y, x] = 200.0
    return cv2.GaussianBlur(img, (0, 0), 1.2)


class FlashTrain(unittest.TestCase):
    def test_row_of_flashes(self):
        d = sky([(x, 60) for x in range(30, 121, 11)])
        self.assertEqual(detect.flash_train(d, 1.0, PATH), 9)

    def test_empty_sky(self):
        self.assertEqual(detect.flash_train(sky(), 1.0, PATH), 0)

    def test_steady_trail(self):
        d = sky()
        d[59:62, 20:150] = 20.0
        self.assertLessEqual(detect.flash_train(d, 1.0, PATH), 1)

    def test_dots_all_around(self):
        d = sky([(x, y) for x in range(30, 121, 11) for y in (46, 60, 74)])
        self.assertEqual(detect.flash_train(d, 1.0, PATH), 0)

    def test_far_from_the_end(self):
        d = sky([(x, 60) for x in range(90, 171, 11)])
        self.assertEqual(detect.flash_train(d, 1.0, PATH), 0)


if __name__ == '__main__':
    unittest.main()
