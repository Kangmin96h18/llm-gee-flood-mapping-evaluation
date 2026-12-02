"""L1 graders for Bmax-Otsu and change detection: positive controls pass, seeded faults fail."""

import tempfile
import unittest
from pathlib import Path

from floodeval import l1
from floodeval.tasks import evaluator_dir, load_task


def ref(task, name):
    return (evaluator_dir(task) / f"{name}.py").read_text(encoding="utf-8")


def grade(task, code):
    with tempfile.TemporaryDirectory() as tmp:
        public = l1.public_check(load_task(task), code, Path(tmp) / "v")
        hidden = l1.hidden_grade(task, code, Path(tmp) / "v")
    return public, hidden


def mutate(code, *pairs):
    for old, new in pairs:
        assert old in code, old
        code = code.replace(old, new, 1)
    return code


class Base(unittest.TestCase):
    TASK = None

    def assertPasses(self, code):
        public, hidden = grade(self.TASK, code)
        self.assertTrue(public.passed, public.feedback)
        self.assertTrue(hidden["strict_success"], [r for r in hidden["fixtures"] if not r["passed"]])
        self.assertEqual(hidden["invalid_input_passed"], hidden["invalid_input_total"])

    def assertRejected(self, code, fixture=None):
        public, hidden = grade(self.TASK, code)
        self.assertFalse(public.passed and hidden["strict_success"])
        failed = {r["name"] for r in hidden["fixtures"] if not r["passed"]}
        if fixture:
            self.assertIn(fixture, failed)
        return public, hidden


class BmaxOtsu(Base):
    TASK = "L1_bmax_otsu"
    A = ref(TASK, "reference_a_numpy")

    def test_reference_a(self):
        self.assertPasses(self.A)

    def test_reference_b(self):
        self.assertPasses(ref(self.TASK, "reference_b_python"))

    def test_cutoff_075_hardcoded(self):
        self.assertRejected(mutate(self.A, ('b > data["bmax_cutoff"]', "b > 0.75")), "cutoff_not_075")

    def test_eligibility_ignored(self):
        self.assertRejected(mutate(self.A, ('if 2 * t["valid_pixels"] < t["tile_pixels"]:', "if False:")),
                            "ineligible_bimodal_tile")

    def test_eligibility_strict(self):
        self.assertRejected(mutate(self.A, ('if 2 * t["valid_pixels"] < t["tile_pixels"]:',
                                            'if 2 * t["valid_pixels"] <= t["tile_pixels"]:')),
                            "eligibility_exactly_half")

    def test_range_ignored(self):
        self.assertRejected(mutate(self.A, ("if lo <= e[s + 1] <= hi]", "]")), "range_restricts_split")

    def test_exclusive_range(self):
        self.assertRejected(mutate(self.A, ("if lo <= e[s + 1] <= hi]", "if lo < e[s + 1] < hi]")),
                            "range_bound_inclusive")

    def test_unnormalised_between_class_variance(self):
        self.assertRejected(mutate(self.A, ("** 2 / var_t)", "** 2)")))

    def test_largest_split_on_ties(self):
        self.assertRejected(mutate(self.A, ("s = min(k for k, v in curve.items() if v >= best - TIE)",
                                            "s = max(k for k, v in curve.items() if v >= best - TIE)")),
                            "exact_tie_pooled")

    def test_average_tile_thresholds(self):
        code = mutate(self.A, (
            "    curve = eta_curve(e, pooled, candidates)\n    best = max(curve.values())\n"
            "    s = min(k for k, v in curve.items() if v >= best - TIE)\n",
            "    picks = []\n"
            "    for i in selected:\n"
            "        cv = eta_curve(e, np.asarray(data['tiles'][i]['counts'], dtype=float), candidates)\n"
            "        bm = max(cv.values()); picks.append(min(k for k, v in cv.items() if v >= bm - TIE))\n"
            "    s = int(round(sum(picks) / len(picks)))\n"
            "    curve = eta_curve(e, pooled, candidates)\n"))
        self.assertRejected(code, "pooled_not_averaged")

    def test_threshold_off_by_one(self):
        public, _ = self.assertRejected(mutate(self.A, ('"threshold": float(e[s + 1])', '"threshold": float(e[s])')))
        self.assertFalse(public.passed)


class ChangeDetection(Base):
    TASK = "L1_change_detection"
    A = ref(TASK, "reference_a_numpy")

    def test_reference_a(self):
        self.assertPasses(self.A)

    def test_reference_b(self):
        self.assertPasses(ref(self.TASK, "reference_b_python"))

    def test_reversed_order(self):
        self.assertRejected(mutate(self.A, ("d = post - pre", "d = pre - post")), "order_and_units")

    def test_linear_ratio(self):
        self.assertRejected(mutate(self.A, ("d = post - pre", "d = 10 ** (post / 10) / 10 ** (pre / 10)")))

    def test_sample_std(self):
        self.assertRejected(mutate(self.A, ("std = float(np.sqrt(((d[both] - mean) ** 2).mean()))",
                                            "std = float(np.std(d[both], ddof=1)) if both.sum() > 1 else 0.0")),
                            "small_sample")

    def test_stats_on_known_only(self):
        code = mutate(self.A, ("    d = post - pre\n", "    d = post - pre\n    stats = both & known & ~perm\n"),
                      ("mean = float(d[both].mean())", "mean = float(d[stats].mean())"),
                      ("((d[both] - mean) ** 2).mean()", "((d[stats] - mean) ** 2).mean()"))
        self.assertRejected(code, "stats_include_masked_jrc")

    def test_boolean_flood_codes(self):
        self.assertRejected(mutate(self.A, ("flood.append(1 if d[i] < threshold else 0)",
                                            "flood.append(bool(d[i] < threshold))")))

    def test_less_or_equal(self):
        self.assertRejected(mutate(self.A, ("1 if d[i] < threshold else 0", "1 if d[i] <= threshold else 0")),
                            "zero_variance_equality")

    def test_permanent_ignored(self):
        self.assertRejected(mutate(self.A, ("elif perm[i]:", "elif False:")), "permanent_and_unknown")

    def test_k_hardcoded(self):
        self.assertRejected(mutate(self.A, ('threshold = mean - data["k"] * std', "threshold = mean - 1.5 * std")),
                            "k_from_input")


class KittlerUnchanged(unittest.TestCase):
    def test_contract_default(self):
        self.assertIs(l1.contract_for(None), l1.contract_for("kittler"))


if __name__ == "__main__":
    unittest.main()
