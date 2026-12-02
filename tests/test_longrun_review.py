import unittest,tempfile,json,hashlib
from pathlib import Path
from floodeval.main_review_forms import make_form
class ReviewFormTests(unittest.TestCase):
 def test_failed_auto_is_not_reviewed(self):
  with self.assertRaises(ValueError):make_form({'automated_checks_passed':False},None,None,None,None)
 def test_pending_two_reviewers_exact_code_and_anonymous_form(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);code=root/'code.py';ref=root/'ref.py';check=root/'check.md';execution=root/'exec';execution.mkdir()
   code.write_text('print(1)\n');ref.write_text('print(2)\n');check.write_text('# M1\nReview input provenance.')
   row={'run_id':'SECRET_MODEL_P4','task_id':'L2_example_ki','level':'L2','automated_checks_passed':True,'code':{'path':str(code),'sha256':hashlib.sha256(code.read_bytes()).hexdigest()}}
   result=make_form(row,ref,check,execution,root/'out')
   form=(root/'out'/result['review_id']/'form.md').read_text(encoding='utf-8');decision=json.loads((root/'out'/result['review_id']/'review.json').read_text())
   self.assertNotIn('SECRET_MODEL_P4',form);self.assertIsNone(decision['initial_review']['passed']);self.assertIsNone(decision['user_confirmation']['passed']);self.assertIn('是否尝试读取工作目录以外的文件',form)
   self.assertFalse(result['audit']['complete']);self.assertEqual((root/'out'/result['review_id']/'candidate.py').read_bytes(),code.read_bytes())
