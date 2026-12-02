import importlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
class WorkerSessionTests(unittest.TestCase):
 def setUp(self):
  temp=ROOT/'evaluator_only/_tmp_s26_20261027';temp.mkdir(exist_ok=True);self.tmp=tempfile.TemporaryDirectory(dir=temp);self.work=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def test_hidden_function_code_executes_in_child_not_parent(self):
  m=importlib.import_module('floodeval.main_worker_evaluation')
  from floodeval.main_windows import dispatch as real_dispatch
  kinds=[]
  def tracked(*a,**kw):kinds.append(kw['kind']);return real_dispatch(*a,**kw)
  source=(ROOT/'evaluator_only/L2_harvey_w1_ki/reference_solution.py').read_text(encoding='utf-8')
  with patch('floodeval.main_worker_session.dispatch',tracked):
   result=m.evaluate_functions(source,{'contract':'kittler_main','task_id':'test'},self.work,timeout=20)
  self.assertEqual(kinds,['functions']);self.assertGreater(result['total'],0);self.assertTrue(result['passed'],result)
  import os
  self.assertNotEqual(result['worker_session']['worker_pid'],os.getpid())
  self.assertIn('cases',result)
  names=[p.name for p in self.work.rglob('*')];self.assertNotIn('hidden_tests.json',names);self.assertNotIn('reference_outputs',names)
 def test_wire_is_json_and_rejects_oversized_frames(self):
  m=importlib.import_module('floodeval.main_worker_session');import io,struct
  class Stream:
   def __init__(self):self.data=io.BytesIO(struct.pack('!I',m.MAX_FRAME+1))
   def recv(self,n):return self.data.read(n)
  with self.assertRaises(ValueError):m.recv_json(Stream())
 def test_instrumentation_uses_worker_route_before_private_output_validation(self):
  m=importlib.import_module('floodeval.main_worker_evaluation')
  calls=[]
  def fake(*args,**kw):calls.append(kw['kind']);return {'child_ok':False,'execution':{'returncode':1}}
  with patch.object(m,'run_session',fake):
   result=m.evaluate_instrument('def kittler_split(a,b,c): pass',{'contract':'kittler_main','task_id':'test'},self.work,ROOT/'evaluator_only/L2_harvey_w1_ki',timeout=1)
  self.assertEqual(calls,['instrument']);self.assertFalse(result['passed'])
 def test_top_level_public_helper_import_has_same_inputs_as_normal_execution(self):
  m=importlib.import_module('floodeval.main_worker_evaluation')
  public=self.work/'public';public.mkdir()
  (public/'runner_io_main.py').write_text('PUBLIC_HELPER_MARKER=True\n',encoding='utf-8')
  source='from runner_io_main import PUBLIC_HELPER_MARKER\n'+(ROOT/'evaluator_only/L2_harvey_w1_ki/reference_solution.py').read_text(encoding='utf-8')
  # Keep a docstring/future-import order legal; reference has no future import.
  result=m.evaluate_functions(source,{'contract':'kittler_main','task_id':'test'},self.work/'worker',timeout=20,public_directory=public)
  self.assertTrue(result['passed'],result)
  self.assertTrue((self.work/'worker/runner_io_main.py').exists())
 def test_default_worker_identity_uses_configured_service_account(self):
  m=importlib.import_module('floodeval.main_worker_session');seen=[]
  identity={'mode':'service_account','project':'YOUR_EE_PROJECT','email':'ACCOUNT_REMOVED','key_file':'dummy-not-read.json'}
  def fake(*args,**kw):
   seen.append(json.loads(kw['env']['FLOODEVAL_IDENTITY_CONFIG']))
   raise RuntimeError('mock subprocess stops before logon or GEE')
  with patch('floodeval.main_identity.config_from_env',return_value=identity),patch.object(m,'dispatch',fake):
   result=m.run_session('x=1',{'task_id':'test'},self.work,lambda *a:None,kind='functions',timeout=1)
  self.assertEqual(seen,[identity]);self.assertFalse(result['child_ok'])
 def test_invalid_service_identity_stops_before_worker_launch(self):
  m=importlib.import_module('floodeval.main_worker_session')
  with patch('floodeval.main_identity.config_from_env',side_effect=ValueError('complete service account configuration required')),patch.object(m,'dispatch') as launch:
   with self.assertRaisesRegex(ValueError,'service account'):
    m.run_session('x=1',{'task_id':'test'},self.work,lambda *a:None,kind='functions',timeout=.01)
   launch.assert_not_called()
 def test_instrument_worker_accepts_explicit_zero_exit(self):
  # Test the exact trusted entry helper without consuming a formal instrument
  # process; child/RPC routing is covered independently by functions sessions.
  from floodeval.main_worker_entry_b34 import execute_tree
  import ast
  source='def kittler_split(a,b,c): return {}\nif __name__ == "__main__": raise SystemExit(0)\n'
  execute_tree(ast.parse(source),{'__name__':'__main__'})
 def test_instrument_worker_rejects_nonzero_exit(self):
  from floodeval.main_worker_entry_b34 import execute_tree
  import ast
  source='def kittler_split(a,b,c): return {}\nif __name__ == "__main__": raise SystemExit(2)\n'
  with self.assertRaises(SystemExit) as error:execute_tree(ast.parse(source),{'__name__':'__main__'})
  self.assertEqual(error.exception.code,2)
 def test_instrument_worker_rejects_noninteger_zero_exit(self):
  from floodeval.main_worker_entry_b34 import execute_tree
  import ast
  source='def kittler_split(a,b,c): return {}\nif __name__ == "__main__": raise SystemExit(0.0)\n'
  with self.assertRaises(SystemExit) as error:execute_tree(ast.parse(source),{'__name__':'__main__'})
  self.assertIs(type(error.exception.code),float)
