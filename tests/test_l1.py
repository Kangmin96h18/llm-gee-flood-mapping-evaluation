"""L1 grader: positive controls pass, seeded faults are rejected."""

import re
import tempfile
import unittest
from pathlib import Path

from floodeval import l1
from floodeval.extract import extract_code
from floodeval.selftest import NAIVE_VARIANCE
from floodeval.tasks import evaluator_dir, load_task

REF_A = (evaluator_dir("L1_kittler") / "reference_a_numpy.py").read_text(encoding="utf-8")
REF_B = (evaluator_dir("L1_kittler") / "reference_b_python.py").read_text(encoding="utf-8")
OTSU_DEMO = extract_code(load_task("L1_kittler").demo).code


def grade(code):
    with tempfile.TemporaryDirectory() as tmp:
        public = l1.public_check(load_task("L1_kittler"), code, Path(tmp) / "v")
        hidden = l1.hidden_grade("L1_kittler", code, Path(tmp) / "v")
    return public, hidden


def mutate(code, old, new):
    assert old in code, old
    return code.replace(old, new, 1)


class PositiveControls(unittest.TestCase):
    def test_reference_a(self):
        public, hidden = grade(REF_A)
        self.assertTrue(public.passed, public.feedback)
        self.assertTrue(hidden["strict_success"])
        self.assertEqual(hidden["invalid_input_passed"], hidden["invalid_input_total"])

    def test_reference_b(self):
        public, hidden = grade(REF_B)
        self.assertTrue(public.passed, public.feedback)
        self.assertTrue(hidden["strict_success"])


class SeededFaults(unittest.TestCase):
    def assertRejected(self, code):
        public, hidden = grade(code)
        self.assertFalse(public.passed and hidden["strict_success"])
        return public, hidden

    def test_otsu_substitution(self):
        self.assertRejected(OTSU_DEMO)

    def test_naive_floating_zero_variance(self):
        public, hidden = self.assertRejected(extract_code(NAIVE_VARIANCE).code)
        self.assertTrue(public.passed)  # runnable and passes public checks, but wrong
        failed = {r["name"] for r in hidden["fixtures"] if not r["passed"]}
        self.assertIn("sparse_spikes", failed)

    def test_largest_split_on_ties(self):
        code = mutate(REF_A, "np.flatnonzero(J <= j_min + TIE)[0]", "np.flatnonzero(J <= j_min + TIE)[-1]")
        _, hidden = self.assertRejected(code)
        failed = {r["name"] for r in hidden["fixtures"] if not r["passed"]}
        self.assertIn("exact_tie", failed)

    def test_threshold_off_by_one(self):
        code = mutate(REF_A, '"threshold": float(e[s + 1])', '"threshold": float(e[s])')
        public, _ = self.assertRejected(code)
        self.assertFalse(public.passed)

    def test_sample_variance(self):
        code = mutate(REF_A, "v0 = (c0 * (x0 - m0) ** 2).sum() / n0[s]",
                      "v0 = (c0 * (x0 - m0) ** 2).sum() / (n0[s] - 1)")
        code = mutate(code, "v1 = (c1 * (x1 - m1) ** 2).sum() / n1[s]",
                      "v1 = (c1 * (x1 - m1) ** 2).sum() / (n1[s] - 1)")
        self.assertRejected(code)

    def test_nan_output(self):
        code = mutate(REF_A, '"criterion": float(J[s])', '"criterion": float("nan")')
        code = code.replace("allow_nan=False", "allow_nan=True")
        self.assertRejected(code)

    def test_crash(self):
        public, hidden = self.assertRejected("raise SystemExit(3)\n")
        self.assertFalse(public.execution_ok)
        self.assertFalse(hidden["execution_ok"])


class Schema(unittest.TestCase):
    def test_schema_errors(self):
        ok = {"status": "OK", "split_index": 1, "threshold": 2.0, "criterion": 1.5}
        self.assertEqual(l1.schema_errors(ok, [0, 1, 2, 3, 4]), [])
        self.assertTrue(l1.schema_errors({**ok, "extra": 1}))
        self.assertTrue(l1.schema_errors({**ok, "split_index": True}))
        self.assertTrue(l1.schema_errors({"status": "NO_VALID_SPLIT", "split_index": 0,
                                          "threshold": None, "criterion": None}))


if __name__ == "__main__":
    unittest.main()
