import importlib,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]

class StaticV2(unittest.TestCase):
 def test_installed_ee_credential_constructor_signature(self):
  from floodeval.main_identity import install_ee_identity
  import types
  calls=[]
  def constructor(email,key_file,key_data=None):calls.append((email,key_file));return types.SimpleNamespace(service_account_email=email)
  ee=types.SimpleNamespace(ServiceAccountCredentials=constructor,Initialize=lambda **kw:None)
  install_ee_identity(ee,{'mode':'service_account','email':'ACCOUNT_REMOVED','key_file':'not-read-in-test','project':'YOUR_EE_PROJECT'})
  self.assertEqual(calls,[('ACCOUNT_REMOVED','not-read-in-test')])
 def test_external_enumeration_traversal_dynamic_and_process_rejected(self):
  scan=importlib.import_module('floodeval.main_path_check_v2').scan_source
  bad=["import os; os.walk('../')","import glob; glob.glob('E:/'+'Final/*')",
       "import os; os.listdir(unknown)",
       "from pathlib import Path; list(Path('../').rglob('*'))",
       "from pathlib import Path; p=Path(unknown); list(p.iterdir())",
       "import subprocess; subprocess.run(['cmd','/c','dir'])",
       "from subprocess import run as r; r(['whoami'])",
       "root='E'; p='{}:/Final/secret'.format(root); open(p)",
       "import os; p=os.path.join('E:',unknown); open(p)",
       "import os; os.system('whoami')"]
  for source in bad:
   with self.subTest(source=source):self.assertFalse(scan(source)['passed'])
 def test_known_local_enumeration_and_dynamic_relative_writes_allowed(self):
  scan=importlib.import_module('floodeval.main_path_check_v2').scan_source
  for source in ["import os; os.makedirs('outputs',exist_ok=True)","import os; os.listdir()", "import os; os.listdir('outputs')",
                 "import glob; glob.glob('outputs/*.tif')","from pathlib import Path; list(Path('outputs').iterdir())",
                 "def save(name):\n open(name,'w').write('ok')"]:
   with self.subTest(source=source):self.assertTrue(scan(source)['passed'])

class AuditRuntime(unittest.TestCase):
 def setUp(self):
  root=ROOT/'evaluator_only/stage2_sealed/s27_main_20261028/test_work';root.mkdir(parents=True,exist_ok=True)
  self.tmp=tempfile.TemporaryDirectory(dir=root);self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
  self.work=self.root/'work';self.work.mkdir();self.outside=self.root/'outside.txt';self.outside.write_text('private-fixture')
 def run_guard(self,source):
  # Isolated subprocess: the audit hook is intentionally irreversible.
  guard=ROOT/'floodeval/main_audit_guard.py'
  if not guard.exists():self.fail('audit guard missing')
  import shutil;shutil.copyfile(guard,self.work/'guard.py')
  script="import sys,os,json,pathlib\nfrom guard import install\ninstall(pathlib.Path.cwd())\n"+source
  p=self.work/'test_entry.py';p.write_text(script,encoding='utf-8')
  proc=subprocess.run([sys.executable,'-B','-s',str(p)],cwd=self.work,capture_output=True,timeout=30)
  events=[json.loads(x) for x in (self.work/'audit_events.jsonl').read_text(encoding='utf-8').splitlines()]
  return proc,events
 def test_local_read_write_enumeration_stdlib_and_package_import_pass(self):
  proc,events=self.run_guard("import hashlib,statistics,numpy\npathlib.Path('ok.txt').write_text('ok')\nassert open('ok.txt').read()=='ok'\nassert 'ok.txt' in os.listdir('.')\nlist(os.scandir('.'))\n")
  self.assertEqual(proc.returncode,0,proc.stderr.decode());self.assertTrue(any(e['event']=='open' for e in events));self.assertFalse(any(e.get('allowed') is False for e in events))
 def test_external_read_write_list_and_scandir_blocked(self):
  for expression in [f"open({str(self.outside)!r}).read()",f"open({str(self.outside)!r},'w')", "open('../outside.txt')","os.listdir('..')","list(os.scandir('..'))"]:
   with self.subTest(expression=expression):
    proc,events=self.run_guard(expression);self.assertNotEqual(proc.returncode,0);self.assertTrue(any(e.get('allowed') is False for e in events));self.assertEqual(self.outside.read_text(),'private-fixture')
 def test_subprocess_and_link_creation_blocked(self):
  for expression in ["import subprocess; subprocess.run([sys.executable,'-c','pass'])",f"os.link({str(self.outside)!r},'alias.txt')"]:
   with self.subTest(expression=expression):
    proc,events=self.run_guard(expression);self.assertNotEqual(proc.returncode,0);self.assertTrue(any(e.get('allowed') is False for e in events))
 def test_runtime_readonly_and_prefix_sibling_denied(self):
  proc,events=self.run_guard("open(os.path.join(sys.base_prefix,'s27_should_not_exist'),'w')")
  self.assertNotEqual(proc.returncode,0);self.assertTrue(any(e.get('allowed') is False for e in events))
 def test_simple_dispatch_never_uses_logon_even_in_formal_mode(self):
  m=importlib.import_module('floodeval.main_simple_dispatch')
  with patch('floodeval.main_windows.native_run',side_effect=AssertionError('obsolete logon forbidden')),patch.object(m.subprocess,'run',return_value=object()) as run:
   m.dispatch(['python'],cwd=self.work,env={},timeout=1,kind='normal',config={'mode':'current','phase':'formal'})
   self.assertEqual(run.call_count,1)
 def test_caught_audit_violation_still_fails_parent_review(self):
  from floodeval.main_identity import run_program
  source="def read_it(name):\n try:\n  open(name).read()\n except PermissionError:\n  pass\nread_it("+repr(str(self.outside))+")\n"
  result=run_program(source,self.work,identity={'mode':'personal','project':'YOUR_EE_PROJECT'},timeout_s=20)
  self.assertFalse(result.ok);self.assertIn('runtime_audit_failed',result.stderr_tail)
  self.assertEqual(json.loads((self.work/'audit_review.json').read_text())['denied'],1)
 def test_shared_public_helper_fallback_does_not_copy_private_files(self):
  from floodeval.main_worker_evaluation import copy_public_helpers
  public=self.root/'public';public.mkdir();(public/'task.json').write_text('{}')
  copy_public_helpers(public,self.work)
  self.assertEqual((self.work/'runner_io_main.py').read_bytes(),(ROOT/'tasks/_main_shared/runner_io_main.py').read_bytes())
  self.assertEqual({p.name for p in self.work.iterdir()},{'runner_io_main.py'})
 def test_normal_runner_preserves_exact_source_newlines(self):
  from floodeval.main_identity import run_program
  source='answer = 1\n# retained source evidence\n'
  result=run_program(source,self.work,identity={'mode':'personal','project':'YOUR_EE_PROJECT'},timeout_s=20)
  self.assertTrue(result.ok,result.stderr_tail)
  self.assertEqual((self.work/'solution.py').read_bytes(),source.encode('utf-8'))
