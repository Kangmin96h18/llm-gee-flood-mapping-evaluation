import itertools,unittest
from fractions import Fraction
from floodeval.gt_selection import mean_abs_delta_f1, rank_models


def model(id,success=.9,delta=.1,l1=.8,first=.7,cost=1):
    exact=Fraction(str(success))
    return dict(id=id,strict_success_rate=success,strict_successes=exact.numerator,strict_runs=exact.denominator,mean_abs_delta_f1=delta,
                l1_pass_rate=l1,first_pass_rate=first,cost=cost)


class GroundTruthSelectionTests(unittest.TestCase):
    def ids(self,rows):return [r['id'] for r in rank_models(rows)]

    def test_no_output_penalty_is_reference_f1_and_is_not_dropped(self):
        r=mean_abs_delta_f1([dict(output_available=False,run_f1=None,reference_f1=.8),
                             dict(output_available=True,run_f1=.5,reference_f1=.7)])
        self.assertAlmostEqual(r,.5)

    def test_all_na_or_empty_mean_is_na_not_zero(self):
        self.assertIsNone(mean_abs_delta_f1([]))
        self.assertIsNone(mean_abs_delta_f1([dict(output_available=False,run_f1=None,reference_f1=None)]))
        self.assertIsNone(mean_abs_delta_f1([dict(output_available=True,run_f1=None,reference_f1=.8)]))

    def test_zero_reference_penalty_remains_zero(self):
        self.assertEqual(mean_abs_delta_f1([dict(output_available=False,run_f1=None,reference_f1=0)]),0)

    def test_strict_success_difference_above_band_cannot_be_overridden(self):
        self.assertEqual(self.ids([model('worse',success=.849999,delta=0),model('better',success=.9,delta=1)]),['better','worse'])

    def test_exact_point_zero_five_is_a_practical_tie(self):
        self.assertEqual(self.ids([model('high',success=.9,delta=.3),model('low',success=.85,delta=.1)]),['low','high'])

    def test_count_derived_exact_boundary_does_not_gain_rounding_tolerance(self):
        high=model('high',success=13/60,delta=.5)
        low=model('low',success=10/60,delta=0)
        high.update(strict_successes=13,strict_runs=60)
        low.update(strict_successes=10,strict_runs=60)
        self.assertEqual(self.ids([high,low]),['low','high'])
        high.update(strict_successes=130000001,strict_runs=600000000,strict_success_rate=130000001/600000000)
        self.assertEqual(self.ids([high,low]),['high','low'])

    def test_exact_counts_are_required_and_display_rate_must_match(self):
        for change in [dict(strict_runs=0),dict(strict_runs=True),dict(strict_successes=-1),
                       dict(strict_successes=11),dict(strict_success_rate=.899999)]:
            row=model('a');row.update(change)
            with self.subTest(change=change),self.assertRaises(ValueError):rank_models([row])
        row=model('a');del row['strict_runs']
        with self.assertRaises(ValueError):rank_models([row])

    def test_each_of_the_remaining_five_keys_can_decide_a_tie(self):
        cases=[(model('a',delta=.2),model('z',delta=.1)),
               (model('a',l1=.7),model('z',l1=.8)),
               (model('a',first=.6),model('z',first=.7)),
               (model('a',cost=2),model('z',cost=1))]
        for a,z in cases:
            with self.subTest(a=a,z=z):self.assertEqual(self.ids([a,z]),['z','a'])
        self.assertEqual(self.ids([model('z'),model('a')]),['a','z'])

    def test_absolute_deviation_not_higher_gt_score_is_preferred(self):
        a=mean_abs_delta_f1([dict(output_available=True,run_f1=.9,reference_f1=.5)])
        b=mean_abs_delta_f1([dict(output_available=True,run_f1=.5,reference_f1=.5)])
        self.assertEqual(self.ids([model('higher_gt',delta=a),model('faithful',delta=b)]),['faithful','higher_gt'])

    def test_best_anchor_prevents_chained_ties_and_is_order_independent(self):
        rows=[model('a',success=.95,delta=.2),model('b',success=.90,delta=.1),model('c',success=.85,delta=0)]
        for permutation in itertools.permutations(rows):self.assertEqual(self.ids(permutation),['b','a','c'])

    def test_undefined_rank_key_and_duplicate_ids_fail_closed(self):
        with self.assertRaises(ValueError):rank_models([model('a',delta=None)])
        with self.assertRaises(ValueError):rank_models([model('a'),model('a')])
        for bad in [model('a',success=1.1),model('a',cost=-1),model('a',l1=float('nan'))]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):rank_models([bad])

    def test_empty_candidates_and_input_immutability(self):
        self.assertEqual(rank_models([]),[])
        a=model('a');before=dict(a);rank_models([a]);self.assertEqual(a,before)


if __name__=='__main__':unittest.main()
