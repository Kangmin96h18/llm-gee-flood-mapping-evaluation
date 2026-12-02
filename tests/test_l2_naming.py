"""Catch missing L2 runner/grader registration while preserving legacy L3."""
import sys,tempfile,unittest
from pathlib import Path

class LevelTwoNaming(unittest.TestCase):
    def test_l2_public_entry_runs_program_and_reports_missing_result(self):
        from floodeval.runner import PUBLIC_CHECKS
        from floodeval.tasks import load_task
        self.assertIn('L2',PUBLIC_CHECKS)
        with tempfile.TemporaryDirectory() as d:
            result=PUBLIC_CHECKS['L2'](load_task('L2_harvey_w0_cd'),'pass\n',Path(d)/'version',sys.executable)
            self.assertFalse(result.passed)

    def test_l2_hidden_entry_grades_migrated_reference_offline(self):
        from floodeval.grade import HIDDEN
        from unittest.mock import patch
        self.assertIn('L2',HIDDEN)
        root=Path(__file__).resolve().parents[1]
        version=root/'evaluator_only/batch_s2_20261026/controls/S15_reference_controls/L2_harvey_w1_ki'
        code=(version/'b6/candidate.py').read_text(encoding='utf-8')
        with patch('floodeval.l3_b6.subprocess.run',side_effect=AssertionError('Offline only')):
            result=HIDDEN['L2']('L2_harvey_w1_ki',code,version)
        self.assertTrue(result['automated_checks_passed'],result)

if __name__=='__main__':unittest.main()
