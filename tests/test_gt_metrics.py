import unittest
import numpy as np
from floodeval.gt_metrics import evaluate, compare_to_reference


class GroundTruthMetricsTests(unittest.TestCase):
    def setUp(self):
        self.gt=np.array([1,0,1,0,1,0,2,255],dtype=np.uint8)
        self.c=np.array([1,1,1,1,1,1,1,0],dtype=bool)
        self.pred=np.array([1,1,0,0,2,255,1,0],dtype=np.uint8)

    def test_unknowns_do_not_shrink_fixed_domain_or_become_nonflood(self):
        r=evaluate(self.pred,self.gt,self.c)
        self.assertEqual(r['counts'],dict(D=6,K=4,TP=1,FP=1,FN=1,TN=1,U1=1,U0=1))
        want=dict(precision=.5,recall=.5,f1_conditional=.5,iou_conditional=1/3,
                  f1_conservative=.4,iou_conservative=.25,accuracy_all=1/3,coverage=2/3)
        for key,value in want.items():self.assertAlmostEqual(r['metrics'][key],value)

    def test_all_unknown_positive_truth_has_zero_conservative_f1_not_na(self):
        r=evaluate(np.array([2,255]),np.array([1,0]),np.ones(2,bool))
        self.assertEqual(r['counts']['U1'],1);self.assertEqual(r['counts']['U0'],1)
        self.assertIsNone(r['metrics']['f1_conditional'])
        self.assertEqual(r['metrics']['f1_conservative'],0)
        self.assertEqual(r['metrics']['coverage'],0)
        self.assertEqual(r['metrics']['accuracy_all'],0)

    def test_all_unknown_negative_truth_keeps_zero_f1_denominator_na(self):
        r=evaluate(np.array([2,255]),np.array([0,0]),np.ones(2,bool))
        self.assertIsNone(r['metrics']['f1_conservative'])
        self.assertIn('f1_conservative',r['na_reasons'])
        self.assertEqual(r['metrics']['coverage'],0)

    def test_no_output_is_not_a_fabricated_all_unknown_prediction(self):
        r=evaluate(None,self.gt,self.c)
        self.assertTrue(all(v is None for v in r['metrics'].values()))
        self.assertEqual(set(r['na_reasons']),set(r['metrics']))
        self.assertEqual(r['counts']['D'],6)
        self.assertIsNone(r['counts']['U1'])
        self.assertEqual(r['deployment_utility']['output_delivered'],0)

    def test_empty_truth_domain_all_metrics_na_with_reasons(self):
        r=evaluate(np.array([0,1]),np.array([2,255]),np.ones(2,bool))
        self.assertTrue(all(v is None for v in r['metrics'].values()))
        self.assertEqual(set(r['na_reasons']),set(r['metrics']))
        self.assertEqual(r['counts']['D'],0)

    def test_perfect_negative_only_output_f1_na_but_accuracy_one(self):
        r=evaluate(np.array([0,0]),np.array([0,0]),np.ones(2,bool))
        self.assertIsNone(r['metrics']['f1_conditional'])
        self.assertEqual(r['metrics']['accuracy_all'],1)
        self.assertEqual(r['metrics']['coverage'],1)

    def test_prediction_outside_county_or_unknown_gt_cannot_change_scores(self):
        other=self.pred.copy();other[6:]=[0,1]
        self.assertEqual(evaluate(other,self.gt,self.c)['metrics'],evaluate(self.pred,self.gt,self.c)['metrics'])

    def test_comparison_reports_both_original_and_common_classified_domains(self):
        reference=np.array([1,0,1,0,1,0,2,255],dtype=np.uint8)
        r=compare_to_reference(self.pred,reference,self.gt,self.c)
        self.assertEqual(r['run']['counts']['D'],6);self.assertEqual(r['reference']['counts']['D'],6)
        self.assertEqual(r['common_classified']['pixels'],4)
        self.assertAlmostEqual(r['delta']['f1_conservative'],-.6)
        self.assertAlmostEqual(r['delta']['coverage'],-1/3)
        self.assertEqual(r['common_classified']['run']['f1_conditional'],.5)
        self.assertEqual(r['common_classified']['reference']['f1_conditional'],1)

    def test_reference_na_propagates_to_delta(self):
        r=compare_to_reference(np.array([1]),np.array([0]),np.array([0]),np.array([True]))
        self.assertIsNone(r['delta']['f1_conservative'])
        self.assertIn('reference',r['delta_na_reasons']['f1_conservative'])

    def test_missing_output_comparison_has_no_common_domain_scores(self):
        r=compare_to_reference(None,self.pred,self.gt,self.c)
        self.assertTrue(all(v is None for v in r['delta'].values()))
        self.assertIsNone(r['common_classified']['pixels'])

    def test_unknown_input_reasons_overlap_without_removing_pixels(self):
        pre=np.ones(8,bool);post=np.ones(8,bool);pre[4]=False;post[5]=False
        r=evaluate(self.pred,self.gt,self.c,input_masks=dict(pre_valid=pre,post_valid=post,jrc_known=np.ones(8,bool)))
        self.assertEqual(r['unknown_input_reasons'],dict(pre_unavailable=1,post_unavailable=1,jrc_unknown=0,unexplained_by_inputs=0))
        self.assertEqual(r['counts']['D'],6)

    def test_uninterpretable_values_shapes_and_county_are_rejected(self):
        for prediction in (np.array([3]*8),np.array([float('nan')]*8),np.array([0])):
            with self.subTest(prediction=prediction),self.assertRaises(ValueError):evaluate(prediction,self.gt,self.c)
        with self.assertRaises(ValueError):evaluate(self.pred,self.gt,self.c.astype(int))
        with self.assertRaises(ValueError):evaluate(self.pred,np.array([3]*8),self.c)


if __name__=='__main__':unittest.main()
