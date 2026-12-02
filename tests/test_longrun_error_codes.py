import unittest
from floodeval.main_error_codes import classify
class ErrorCodeTests(unittest.TestCase):
 def test_pending_manual_is_not_failure_or_success(self):
  self.assertEqual(classify({'outcome':'public_checks_passed'},execution={'automated_checks_passed':True}),'MANUAL_PENDING')
 def test_public_success_does_not_hide_b6_failure(self):
  self.assertEqual(classify({'outcome':'public_checks_passed'},{'passed':True},{'grade':{'checks':{'scalar_equal':True,'b6_passed':False}}}),'B6_DATAFLOW')
 def test_truncation_and_refusal_precede_no_code(self):
  rec={'outcome':'version_budget_exhausted','versions':[{'extraction':{'rule':'none'}}]}
  self.assertEqual(classify(rec,responses=[{'choices':[{'finish_reason':'length'}]}]),'TRUNCATED')
  self.assertEqual(classify(rec,responses=[{'choices':[{'message':{'refusal':'blocked'}}]}]),'REFUSAL')
  self.assertEqual(classify(rec),'NO_CODE')
