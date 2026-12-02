import importlib,json,tempfile,unittest
from pathlib import Path
class Interrupted(BaseException):pass
class DurableReplayTests(unittest.TestCase):
 def setUp(self):
  base=Path(__file__).resolve().parents[1]/'evaluator_only/stage2_sealed/longrun_20261028/test_temp';base.mkdir(parents=True,exist_ok=True)
  self.tmp=tempfile.TemporaryDirectory(dir=base);self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.work=self.root/'visible';self.work.mkdir();(self.work/'card.md').write_text('public')
  self.module=importlib.import_module('floodeval.main_resume')
 def response(self,code,tokens=10):return {'choices':[{'message':{'role':'assistant','content':'```python\n'+code+'\n```'},'finish_reason':'stop'}],'usage':{'completion_tokens':tokens,'prompt_tokens':1,'cost':0},'simulation':True}
 def test_completed_action_replayed_without_request_or_eval_duplication(self):
  calls=[];checks=[];replies=[self.response('bad=1'),self.response('good=1')]
  def provider(request,index):calls.append(index);return replies[index]
  def check(code,version,remaining):checks.append(code);return {'passed':'good' in code,'feedback':'feedback'}
  def cut(kind,index):
   if kind=='public':raise Interrupted()
  kwargs=dict(provider=provider,messages=[],mode='fixed',directory=self.root/'run',workspace=self.work,public_check=check,probe=lambda c,t:{'ok':True},identity={'simulation':True},wall=lambda:1000)
  with self.assertRaises(Interrupted):self.module.run_resumable(**kwargs,after_commit=cut)
  result=self.module.run_resumable(**kwargs)
  self.assertEqual(calls,[0,1]);self.assertEqual(checks,['bad=1\n','good=1\n']);self.assertEqual(result['n_versions'],2);self.assertEqual(result['output_tokens'],20);self.assertEqual(len(result['calls']),2)
  again=self.module.run_resumable(**kwargs);self.assertEqual(result,again);self.assertEqual(calls,[0,1])
 def test_unknown_inflight_action_blocks_instead_of_repeat(self):
  calls=[]
  def crash(request,index):calls.append(index);raise Interrupted()
  kwargs=dict(provider=crash,messages=[],mode='fixed',directory=self.root/'run',workspace=self.work,public_check=lambda *a:{},probe=lambda *a:{},wall=lambda:1000)
  with self.assertRaises(Interrupted):self.module.run_resumable(**kwargs)
  with self.assertRaises(self.module.ResumeBlocked):self.module.run_resumable(**kwargs)
  self.assertEqual(calls,[0])
 def test_resume_does_not_reset_original_wall_deadline(self):
  t=[1000];calls=[]
  def provider(request,index):calls.append(index);return self.response('good=1')
  def cut(kind,index):raise Interrupted()
  kwargs=dict(provider=provider,messages=[],mode='fixed',directory=self.root/'run',workspace=self.work,public_check=lambda *a:self.fail('expired'),probe=lambda *a:{},wall=lambda:t[0])
  with self.assertRaises(Interrupted):self.module.run_resumable(**kwargs,after_commit=cut)
  t[0]=3701;result=self.module.run_resumable(**kwargs)
  self.assertEqual(result['outcome'],'wall_timeout');self.assertEqual(result['output_tokens'],10);self.assertEqual(calls,[0])
 def test_workspace_change_blocks_resume(self):
  kwargs=dict(provider=lambda *a:self.response('x=1'),messages=[],mode='fixed',directory=self.root/'run',workspace=self.work,public_check=lambda *a:{'passed':True},probe=lambda *a:{},wall=lambda:1000)
  self.module.run_resumable(**kwargs);(self.work/'card.md').write_text('changed')
  with self.assertRaises(self.module.ResumeBlocked):self.module.run_resumable(**kwargs)
