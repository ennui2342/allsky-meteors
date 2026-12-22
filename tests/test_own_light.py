"""detect.own_light: real light against a raindrop's dark patch going away."""
import sys
import unittest
from pathlib import Path

import cv2
import numpy

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from allsky_meteors import detect  # noqa: E402

P1, P2 = numpy.array([60.0, 60.0]), numpy.array([110.0, 90.0])


def sky(level=0):
    """Sky with a gradient, and a line `level` brighter than it."""
    img = numpy.tile(numpy.linspace(80, 100, 200, dtype=numpy.float32), (160, 1))
    line = numpy.zeros_like(img)
    cv2.line(line, (60, 60), (110, 90), 1.0, 3)
    return img + level * line


class OwnLight(unittest.TestCase):
    def test_meteor(self):
        cur = sky(20)
        self.assertAlmostEqual(detect.own_light(cur, cur - sky(), P1, P2), 1.0, delta=0.1)

    def test_drop_that_went_away(self):
        cur = sky()
        self.assertAlmostEqual(detect.own_light(cur, cur - sky(-20), P1, P2), 0.0, delta=0.1)


if __name__ == '__main__':
    unittest.main()
