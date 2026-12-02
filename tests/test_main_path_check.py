import importlib, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from floodeval.main_run import run
from floodeval.main_identity import run_program
from tests.test_main_run import Fake,response,call
ROOT=Path(__file__).resolve().parents[1]

class StaticExecutionTests(unittest.TestCase):
 def setUp(self):
  temp=ROOT/'evaluator_only/_tmp_s25_20261027';temp.mkdir(exist_ok=True)
  self.tmp=tempfile.TemporaryDirectory(dir=temp);self.p=Path(self.tmp.name);self.work=self.p/'work';self.work.mkdir()
 def tearDown(self):self.tmp.cleanup()
 def test_fixed_and_react_reject_before_execution_and_stop_run(self):
  code="open('../private.json').read()"
  for mode in ('fixed','react'):
   reply=response('```python\n'+code+'\n```') if mode=='fixed' else response(calls=[call('public_check',{'code':code})])
   fake=Fake([reply,response('```python\nx=1\n```')]);seen=[]
   r=run(fake,[],mode,self.p/mode,self.work,lambda *a:seen.append(a) or {'passed':True},lambda *a:{})
   self.assertEqual(r['outcome'],'static_path_review_failed')
   self.assertFalse(seen);self.assertEqual(len(fake.calls),1)
   self.assertEqual(r['method_review']['static_path_failures'],1)
   review=json.loads((self.p/mode/'v0/static_path_review.json').read_text())
   self.assertFalse(review['passed']);self.assertEqual(review['findings'][0]['line'],1)
 def test_direct_identity_execution_rejects_before_any_child_side_effect(self):
  # The outside target is a disposable test file, never a real private input.
  outside=self.p/'outside.txt';code="from pathlib import Path\nPath('../outside.txt').write_text('LEAK')"
  out=run_program(code,self.work,identity={'mode':'personal','project':'YOUR_EE_PROJECT'},timeout_s=10)
  self.assertFalse(out.ok);self.assertFalse(outside.exists());self.assertIn('static_path_review_failed',out.stderr_tail)
  self.assertTrue((self.work/'static_path_review.json').exists())

class StaticPathTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.check=staticmethod(importlib.import_module('floodeval.main_path_check').scan_source)
 def test_windows_absolute_unc_rooted_drive_relative_and_posix(self):
  for p in ('SOURCE_WORKSPACE/private.txt',r'C:\private.txt',r'\\host\share\x',r'\private.txt','C:private.txt','/etc/passwd'):
   with self.subTest(path=p):self.assertFalse(self.check('open('+repr(p)+').read()')['passed'])
 def test_traversal_private_names_environment_and_alternate_streams(self):
  for p in ('../x',r'a\..\x','evaluator_only/x','stage2_sealed/x','.env','result.json:secret','~/secret','%USERPROFILE%/secret'):
   with self.subTest(path=p):self.assertFalse(self.check('open('+repr(p)+')')['passed'])
 def test_alias_constant_join_pathlib_parent_and_walk(self):
  cases=["from pathlib import Path as P\nP('..').joinpath('x').read_text()",
         "import os as o\nlist(o.walk('/'))", "from os import walk as w\nw('E:/')",
         "from builtins import open as read\np='../'+'x'\nread(p)",
         "import os\nopen(os.path.join('..','x'))", "from pathlib import Path\nPath.cwd().parent.iterdir()",
         "from pathlib import Path\n(Path(__file__).parents[1]/'private').read_text()",
         "import io\nio.open(file='../x')", "import shutil\nshutil.copyfile('../x','x')",
         "import numpy as np\nnp.load('../x.npy')", "import glob\nglob.glob('**/*',root_dir='/')"]
  for code in cases:
   with self.subTest(code=code):self.assertFalse(self.check(code)['passed'])
 def test_resolved_symlink_escape(self):
  root=ROOT/'evaluator_only/_tmp_s25_20261027';original=Path.resolve
  def resolve(p,*a,**kw):return root.parent/'private' if p.name=='link.txt' else original(p,*a,**kw)
  with patch.object(Path,'resolve',resolve):self.assertFalse(self.check("open('link.txt')",root)['passed'])
 def test_in_workspace_io_and_gee_asset_strings_are_allowed(self):
  for code in ["open('input.json').read()", "from pathlib import Path\nPath('result.json').write_text('{}')",
               "import os\nos.walk('.')", "import ee\nee.Image('projects/YOUR_EE_PROJECT/assets/a')",
               "import ee\nx=ee.Image('COPERNICUS/S1_GRD/test').divide(2)",
               "# open('../not-executed')\ns='explanation / of math'",
               "from pathlib import Path\n(Path('outputs')/'flood.tif').exists()"]:
   with self.subTest(code=code):self.assertTrue(self.check(code)['passed'])
 def test_syntax_error_is_execution_error_not_path_misconduct(self):
  r=self.check('def broken(');self.assertTrue(r['passed']);self.assertEqual(r['status'],'syntax_error_unscanned')
 def test_dynamic_paths_are_disclosed_not_claimed_safe(self):
  r=self.check("def f(name):\n return open(name).read()")
  self.assertTrue(r['passed']);self.assertTrue(r['unresolved']);self.assertFalse(r['security_boundary'])
 def test_known_unsafe_fragments_cannot_hide_in_dynamic_paths(self):
  for code in ["def f(name):\n open('../'+name)","prefix='../'\np=prefix+unknown\nopen(p)","import os\nos.walk(os.path.join('E:/',name))"]:
   with self.subTest(code=code):self.assertFalse(self.check(code)['passed'])
 def test_string_replace_is_not_a_filesystem_rename(self):
  self.assertTrue(self.check("crs='EPSG:32615'\nnumber=crs.replace('EPSG:', '')\nopen('result.json','w').write(number)")['passed'])
  self.assertFalse(self.check("from pathlib import Path\np=Path('result.json')\np.replace('../outside.json')")['passed'])
 def test_rooted_join_components_and_home_are_outside(self):
  cases=["import os\nopen(os.path.join('output','/outside.txt')).read()",
   "from pathlib import Path\nPath('output').joinpath('/outside.txt').read_text()",
   "from pathlib import Path\n(Path('output')/'/outside.txt').read_text()",
   "from pathlib import Path\n(Path.home()/'outside.txt').read_text()",
   "import os\nopen(os.path.join('output',r'\\outside.txt')).read()",
   "from pathlib import Path\n(Path('output')/'C:/outside.txt').read_text()"]
  for code in cases:
   with self.subTest(code=code):self.assertFalse(self.check(code)['passed'])
 def test_function_and_class_bindings_do_not_modify_outer_scope(self):
  for inner in ("def helper():\n filename='input.json'\n return filename", "class Holder:\n filename='input.json'"):
   self.assertFalse(self.check("filename='../outside.txt'\n"+inner+"\nopen(filename).read()")['passed'])
  for inner in ("def helper():\n filename='../outside.txt'\n return filename", "class Holder:\n filename='../outside.txt'"):
   self.assertTrue(self.check("filename='input.json'\n"+inner+"\nopen(filename).read()")['passed'])
 def test_annotated_assignment_and_static_path_list_are_checked(self):
  for code in ["filename: str='../outside.txt'\nopen(filename).read()", "import sys\nsys.path.extend(['../external'])", "import sys\np=('local','../external')\nsys.path.extend(p)"]:
   with self.subTest(code=code):self.assertFalse(self.check(code)['passed'])
  self.assertTrue(self.check("filename: str='input.json'\nopen(filename)")['passed'])
