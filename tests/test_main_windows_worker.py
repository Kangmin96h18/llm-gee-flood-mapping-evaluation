import json,tempfile,unittest,importlib
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
# B21 retired these worker-only contracts. Keep their assertions against the
# byte-preserved pre-B21 implementation; active current-user behavior is tested
# by test_main_simple and test_main_worker_sessions. Native logon stays mocked.
import importlib.util
_spec=importlib.util.spec_from_file_location('_archived_s26_identity',ROOT/'evaluator_only/stage2_sealed/s27_main_20261028/before/floodeval/main_identity.py')
_prior=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_prior)
run_program=_prior.run_program
class WorkerDispatchTests(unittest.TestCase):
 def setUp(self):
  p=ROOT/'evaluator_only/_tmp_s26_20261027';p.mkdir(exist_ok=True)
  self.tmp=tempfile.TemporaryDirectory(dir=p);self.work=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def test_formal_missing_worker_fails_without_current_user_fallback(self):
  with patch.dict('os.environ',{'FLOODEVAL_EXECUTION_PHASE':'formal'},clear=False):
   with self.assertRaisesRegex(RuntimeError,'worker'):
    run_program("print('must not launch')",self.work,identity={'mode':'personal','project':'YOUR_EE_PROJECT'})
 def test_four_modes_use_same_worker_dispatch(self):
  m=importlib.import_module('floodeval.main_windows');seen=[]
  def fake(argv,**kwargs):
   seen.append((argv,kwargs));return type('Result',(),{'returncode':0,'stdout':b'ok','stderr':b''})()
  cfg={'mode':'worker','phase':'formal','username':'FloodEvalWorker','domain':'.','credential_target':'FloodEvalWorker/S2.6','python':str(ROOT/'fake/python.exe')}
  for kind in ('normal','functions','instrument','probe'):
   r=m.dispatch(['python','candidate.py'],cwd=self.work,env={'OPENROUTER_API_KEY':'do-not-copy','SYSTEMROOT':'C:\\Windows'},timeout=1,kind=kind,config=cfg,worker_backend=fake)
   self.assertEqual(r.returncode,0);self.assertEqual(seen[-1][1]['kind'],kind);self.assertNotIn('OPENROUTER_API_KEY',seen[-1][1]['env'])
  self.assertEqual(len(seen),4)
 def test_worker_failure_is_sanitized_and_never_falls_back(self):
  m=importlib.import_module('floodeval.main_windows')
  def fake(*a,**kw):raise RuntimeError('password=SECRET_SENTINEL')
  cfg={'mode':'worker','phase':'formal','username':'FloodEvalWorker','domain':'.','credential_target':'worker','python':'python.exe'}
  with self.assertRaises(RuntimeError) as err:m.dispatch(['python','x'],cwd=self.work,env={},timeout=1,kind='normal',config=cfg,worker_backend=fake)
  self.assertNotIn('SECRET_SENTINEL',str(err.exception));self.assertIn('worker',str(err.exception).lower())
 def test_formal_explicit_current_is_rejected(self):
  m=importlib.import_module('floodeval.main_windows')
  with self.assertRaisesRegex(RuntimeError,'worker'):m.dispatch(['python'],cwd=self.work,env={},timeout=1,kind='probe',config={'phase':'formal','mode':'current'})
 def test_calibration_current_mode_stays_explicit(self):
  m=importlib.import_module('floodeval.main_windows')
  r=m.config_from_env({'FLOODEVAL_EXECUTION_PHASE':'calibration'});self.assertEqual(r['mode'],'current');self.assertTrue(r['isolation_not_active'])
 def test_invalid_kind_does_not_launch(self):
  m=importlib.import_module('floodeval.main_windows')
  with self.assertRaises(ValueError):m.dispatch(['python'],cwd=self.work,env={},timeout=1,kind='arbitrary',config={'mode':'current','phase':'offline'})
 def test_stage_only_copies_public_inputs_and_collects_outputs(self):
  import subprocess
  m=importlib.import_module('floodeval.main_windows');root=self.work/'jobs';root.mkdir();source=self.work/'evaluation';source.mkdir()
  (source/'task.json').write_text('{}');(source/'hidden_tests.json').write_text('{"private":true}');(source/'expected.json').write_text('{"private":true}')
  config={'mode':'worker','phase':'formal','username':'FloodEvalWorker','domain':'.','credential_target':'worker','python':'python.exe','workspace_root':str(root)}
  seen=[]
  def fake(argv,**kw):
   seen.append(kw);p=kw['cwd'];self.assertFalse((p/'hidden_tests.json').exists());self.assertFalse((p/'expected.json').exists());self.assertTrue((p/'task.json').exists())
   (p/'result.json').write_text('{"ok":true}');return subprocess.CompletedProcess(argv,0,b'ok',b'')
  with patch.object(m,'native_run',fake):result=run_program("print('ok')",source,identity={'mode':'personal','project':'YOUR_EE_PROJECT'},windows=config)
  self.assertTrue(result.ok);self.assertEqual(json.loads((source/'result.json').read_text()),{'ok':True});self.assertEqual(seen[0]['kind'],'normal')
