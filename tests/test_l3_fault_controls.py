"""Regress the current grader against real GEE positive/negative control artifacts, offline."""
import hashlib,json,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
HERE=ROOT/'evaluator_only/batch_s2_20261026/controls'
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

class ActualGEEControls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.test_runner_io_main import load
        load()
        cls.manifest=read(HERE/'S17_fault_manifest.json')

    def test_current_grader_accepts_all_reference_outputs(self):
        from floodeval.l3_main import hidden_grade
        with patch('floodeval.l3_b6.subprocess.run',side_effect=AssertionError('Offline regression must use existing evidence')):
            for version in sorted((HERE/'S15_reference_controls').iterdir()):
                with self.subTest(task=version.name):
                    code=(version/'b6/candidate.py').read_text(encoding='utf-8')
                    result=hidden_grade(version.name,code,version)
                    self.assertTrue(result['automated_checks_passed'],result)

    def test_current_grader_rejects_every_wrong_program(self):
        from floodeval.l3_main import hidden_grade
        with patch('floodeval.l3_b6.subprocess.run',side_effect=AssertionError('Offline regression must not invoke GEE')):
            for fault,record in self.manifest.items():
                with self.subTest(fault=fault):
                    version=HERE/'S17_controls'/fault
                    self.assertTrue((version/'control_result.json').exists(),'Complete the documented control build before running regression')
                    self.assertEqual(hashlib.sha256((version/'candidate.py').read_bytes()).hexdigest(),record['source_sha256'])
                    result=hidden_grade(record['task_id'],(version/'candidate.py').read_text(encoding='utf-8'),version)
                    self.assertFalse(result['automated_checks_passed']);self.assertFalse(result['strict_success'])
                    if fault in ('exclusive_range','uncalled_function','ignored_return','hardcoded_arguments'):
                        self.assertEqual(result['public_problems'],[])
                        self.assertTrue(all(v for k,v in result['checks'].items() if k!='b6_passed'))
                        self.assertFalse(result['checks']['b6_passed'])

    def test_wrong_numerical_functions_fail_current_hidden_adapters(self):
        from floodeval.l3_functions import load_without_flow,evaluate_cases
        for fault,contract in (('unnormalized_bmax','bmax_otsu'),('exclusive_range','bmax_otsu'),('sample_sigma','change_detection')):
            with self.subTest(fault=fault):self.assertFalse(evaluate_cases(load_without_flow(HERE/'S17_controls'/fault/'candidate.py'),contract)['passed'])

    def test_current_probe_return_checker_rejects_unused_and_ignored(self):
        from floodeval.l3_instrument import Probe
        for fault,key in (('uncalled_function','one_call'),('ignored_return','return_used_in_result')):
            with self.subTest(fault=fault):
                version=HERE/'S17_controls'/fault;origin=read(version/'b6/instrument_origin.json');run=Path(origin['run'])
                cfg=read(run/'work/task.json');cfg['task_id']=cfg['task_id'].replace('L3_harvey_','L2_harvey_',1);probe=Probe(cfg,ROOT/'evaluator_only'/cfg['task_id'])
                probe.calls=read(run/'instrument_trace.json')['calls']
                self.assertFalse(probe.validate_outputs(run/'work')[key])

    def test_current_probe_argument_checker_rejects_hardcoded_input(self):
        from floodeval.l3_instrument import Probe
        from floodeval.l3_functions import load_without_flow
        version=HERE/'S17_controls/hardcoded_arguments';origin=read(version/'b6/instrument_origin.json');run=Path(origin['run'])
        cfg=read(run/'work/task.json');cfg['task_id']=cfg['task_id'].replace('L3_harvey_','L2_harvey_',1);probe=Probe(cfg,ROOT/'evaluator_only'/cfg['task_id'])
        for reply in read(run/'instrument_trace.json')['replies']:probe.mutate(reply['actual'])
        ref=read(ROOT/'evaluator_only'/cfg['task_id']/'reference_outputs/result.json')
        function=load_without_flow(version/'candidate.py').cd_threshold
        with self.assertRaisesRegex(AssertionError,'argument flow'):probe.wrap(function)(ref['n'],ref['sum_d'],ref['sum_d2'],cfg['k'])

    def test_current_probe_return_checker_accepts_each_algorithm(self):
        from floodeval.l3_instrument import Probe
        for task_id in ('L2_harvey_w0_bo','L2_harvey_w0_cd','L2_harvey_w1_ki'):
            with self.subTest(task_id=task_id):
                origin=read(HERE/'S15_reference_controls'/task_id/'b6/instrument_origin.json');run=Path(origin['run'])
                cfg=read(run/'work/task.json');cfg['task_id']=cfg['task_id'].replace('L3_harvey_','L2_harvey_',1);probe=Probe(cfg,ROOT/'evaluator_only'/task_id);probe.calls=read(run/'instrument_trace.json')['calls']
                self.assertTrue(all(probe.validate_outputs(run/'work').values()))

if __name__=='__main__':unittest.main()
