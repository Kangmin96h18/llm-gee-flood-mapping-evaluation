import hashlib,importlib.util,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from floodeval.tasks import ROOT,TaskPacket
from floodeval.sandbox import ExecResult
from floodeval.main_run import run
from floodeval.main_mock import ScriptedClient,code_response
HERE=ROOT/'evaluator_only/stage2_sealed/longrun_20261027';sys.path.insert(0,str(HERE))
import main_execution as implementation
class ExecutionRegressions(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory(dir=ROOT/'evaluator_only/_tmp_longrun_20261027');self.p=Path(self.tmp.name)
 def tearDown(self):self.tmp.cleanup()
 def test_candidate_source_preserves_exact_lf_bytes(self):
  code='x = 1\nprint(x)\n';ws=self.p/'visible';ws.mkdir()
  run(ScriptedClient([code_response(code)]),[],'fixed',self.p/'run',ws,lambda c,v,t:{'passed':True},lambda c,t:{})
  self.assertEqual((self.p/'run/v0/code.py').read_bytes(),code.encode('utf-8'))
 def test_from_import_receives_public_main_helper(self):
  packet=self.p/'packet';(packet/'public').mkdir(parents=True);(packet/'public/task.json').write_text('{}')
  task=TaskPacket('test','L2',packet,{'timeout_s':20});scorer=types.SimpleNamespace(output_problems=lambda w,c:([],{'mask_violations':{}}))
  ex=implementation.MainExecutor();ex.ctx=types.SimpleNamespace(task=lambda t:task,scorer=lambda:scorer)
  version=self.p/'version';version.mkdir()
  def execute(code,work,**kwargs):
   self.assertTrue((work/'runner_io_main.py').exists());return ExecResult(0,False,.01,'','')
  with patch.object(implementation,'run_program',execute):self.assertTrue(ex.public('test','from runner_io_main import get_inputs\n',version,60)['passed'])
