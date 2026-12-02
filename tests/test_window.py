"""Window selection helpers."""

import importlib.util
import unittest

import numpy as np

from floodeval import window_select as ws
from floodeval.tasks import evaluator_dir

spec = importlib.util.spec_from_file_location("ref_a", evaluator_dir("L1_kittler") / "reference_a_numpy.py")
REF = importlib.util.module_from_spec(spec)
spec.loader.exec_module(REF)


class Window(unittest.TestCase):
    def test_candidate_order(self):
        c = ws.candidates()
        self.assertEqual(len(c), 104)
        self.assertEqual(c[:2], [(0, 0), (0, 512)])
        self.assertEqual(c[12], (0, 6061))
        self.assertEqual(c[-1], (3348, 6061))
        self.assertTrue(all(r + 4096 <= 7444 and col + 4096 <= 10167 for r, col in c))

    def test_histogram_semantics(self):
        h = ws.histogram_counts(np.array([-40.0, -39.9, 9.99, 10.0, -41.0, np.float32(-20.0)]))
        self.assertEqual(h.sum(), 4)  # 10.0 and -41 excluded
        self.assertEqual(h[0], 2)
        self.assertEqual(h[255], 1)
        self.assertEqual(h[int(20 / ws.BIN_WIDTH)], 1)

    def test_stats_and_split(self):
        n = 64
        county = np.zeros((n, n), np.uint8); county[:, :48] = 1
        valid = np.ones((n, n), bool)
        jrc = np.ones((n, n), np.uint8); jrc[0, :] = 0
        labels = np.zeros((n, n), np.uint8); labels[10:20, 10:20] = 1; labels[:, 60:] = 255
        s = ws.candidate_stats(county, valid, valid, jrc, labels)
        self.assertEqual(s["counts"]["C"], 64 * 48)
        self.assertEqual(s["counts"]["E"], 63 * 48)
        self.assertEqual(s["counts"]["F"], 100)
        rng = np.random.default_rng(0)
        vv = np.where(rng.random((n, n)) < 0.3, rng.normal(-20, 1.5, (n, n)), rng.normal(-8, 2, (n, n)))
        out = ws.split_check(county, vv, valid, REF.kittler)
        self.assertEqual(out["status"], "OK")
        self.assertTrue(-17 < out["threshold"] < -11)


if __name__ == "__main__":
    unittest.main()
