import copy,importlib,json,unittest
from pathlib import Path
import numpy as np
import hashlib,tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
class MaskCompleteness(unittest.TestCase):
    def setUp(self):
        self.m=importlib.import_module('floodeval.l3_main')
        self.d={k:np.ones((2,4),bool) for k in ('county','pre_valid','post_valid','jrc_known')}
        self.d['county'][1,3]=False;self.d['pre_valid'][0,0]=False;self.d['post_valid'][0,1]=False;self.d['jrc_known'][0,2]=False
        self.r={n:np.zeros((2,4),np.uint8) for n in ('pre_water','post_water','flood')}
        self.result={'status':'OK','pre':{'status':'OK'},'post':{'status':'OK'}}
    def test_complete_zeros_pass(self):
        self.assertEqual(self.m.mask_completeness(self.result,self.r,self.d,{'contract':'bmax_otsu'}),{'pre_water':0,'post_water':0,'flood':0})
    def test_lost_zero_mask_counted_only_in_required_domain(self):
        self.r['pre_water'][:]=2;self.r['flood'][:]=255
        counts=self.m.mask_completeness(self.result,self.r,self.d,{'contract':'kittler_main'})
        self.assertEqual(counts,{'pre_water':6,'post_water':0,'flood':4})
    def test_no_result_date_skips_only_its_water_and_flood(self):
        self.result['pre']['status']='NO_BIMODAL_TILE';self.r['pre_water'][:]=2;self.r['flood'][:]=2;self.r['post_water'][1,1]=2
        self.assertEqual(self.m.mask_completeness(self.result,self.r,self.d,{'contract':'bmax_otsu'}),{'post_water':1})
    def test_cd_has_only_flood_and_no_result_is_empty(self):
        self.r['flood'][1,0]=2
        self.assertEqual(self.m.mask_completeness(self.result,self.r,self.d,{'contract':'change_detection'}),{'flood':1})
        self.result['status']='NO_VALID_PIXELS'
        self.assertEqual(self.m.mask_completeness(self.result,self.r,self.d,{'contract':'change_detection'}),{})
    def test_bad_input_cache_cannot_silently_skip(self):
        self.d['county']=np.ones((1,1),bool)
        with self.assertRaises(ValueError):self.m.mask_completeness(self.result,self.r,self.d,{'contract':'bmax_otsu'})

class HiddenFunctions(unittest.TestCase):
    def test_all_reference_function_adapters(self):
        from floodeval.l3_functions import load_without_flow,evaluate_cases
        total=0
        for task_id,contract in [('L2_harvey_w0_bo','bmax_otsu'),('L2_harvey_w0_cd','change_detection'),('L2_harvey_w1_ki','kittler_main'),('L2_harvey_w1_bo','bmax_otsu'),('L2_harvey_w1_cd','change_detection')]:
            module=load_without_flow(ROOT/'evaluator_only'/task_id/'reference_solution.py')
            result=evaluate_cases(module,contract)
            self.assertTrue(result['passed'],result);total+=result['base_total']
        self.assertEqual(total,71)
    def test_wrong_sample_sigma_is_rejected(self):
        from floodeval.l3_functions import evaluate_cases
        from types import SimpleNamespace
        import math
        def bad(n,s,s2,k):
            if not n:return dict(status='NO_VALID_PIXELS',mean=None,std=None,threshold=None)
            mean=s/n;std=math.sqrt(max((s2-s*s/n)/max(1,n-1),0))
            return dict(status='OK',mean=mean,std=std,threshold=mean-k*std)
        result=evaluate_cases(SimpleNamespace(cd_threshold=bad),'change_detection')
        self.assertFalse(result['passed']);self.assertGreater(result['failed'],0)

    def test_import_must_not_start_GEE(self):
        from floodeval.l3_functions import load_without_flow
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'candidate.py';p.write_text('import ee\nee.Initialize()\n',encoding='utf-8')
            with self.assertRaisesRegex(RuntimeError,'B6'):load_without_flow(p)

    def test_pure_function_file_io_rejected(self):
        from floodeval.l3_functions import evaluate_cases
        from types import SimpleNamespace
        def bad(*args):
            with open(__file__):return {}
        outcome=evaluate_cases(SimpleNamespace(cd_threshold=bad),'change_detection')
        self.assertFalse(outcome['passed']);self.assertTrue(all('B6' in c['problems'][0] for c in outcome['cases']))

    def test_failed_functions_stop_before_live_instrumentation(self):
        from floodeval.l3_b6 import evaluate
        code='def cd_threshold(n,s,s2,k):\n    return {}\n'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'execution_budget.json').write_text(json.dumps({'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'elapsed_seconds':0}),encoding='utf-8')
            result=evaluate('L2_harvey_w0_cd',code,p)
            self.assertFalse(result['passed']);self.assertEqual(result['reason'],'functions execution failed')
            self.assertFalse((p/'b6/instrument_work').exists())

    def test_exhausted_shared_budget_does_not_launch_probe(self):
        from floodeval.l3_b6 import evaluate
        code='pass\n'
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'execution_budget.json').write_text(json.dumps({'source_sha256':hashlib.sha256(code.encode()).hexdigest(),'elapsed_seconds':1200}),encoding='utf-8')
            with patch('floodeval.l3_b6.subprocess.run',side_effect=AssertionError('must not launch')):
                result=evaluate('L2_harvey_w0_cd',code,p)
            self.assertFalse(result['passed']);self.assertIn('budget exhausted',result['reason'])

if __name__=='__main__':unittest.main()
