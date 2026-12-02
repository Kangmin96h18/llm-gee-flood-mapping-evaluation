import json,tempfile,unittest
from unittest.mock import patch
from pathlib import Path
from floodeval.main_run import run,read_file,BUDGET

def response(text='',calls=None,tokens=10):
 return {'choices':[{'message':{'role':'assistant','content':text,**({'tool_calls':calls} if calls else {})}}],'usage':{'prompt_tokens':1,'completion_tokens':tokens}}
def call(name,args,i=1):return {'id':str(i),'type':'function','function':{'name':name,'arguments':json.dumps(args)}}
class Fake:
 def __init__(self,items):self.items=list(items);self.calls=[]
 def complete(self,**kw):self.calls.append(kw);return self.items.pop(0)
class MainRunTests(unittest.TestCase):
 def setUp(self):
  temp_root=Path(__file__).resolve().parents[1]/'evaluator_only/_tmp_longrun_20261027';temp_root.mkdir(exist_ok=True)
  self.tmp=tempfile.TemporaryDirectory(dir=temp_root);self.root=Path(self.tmp.name);self.ws=self.root/'visible';self.ws.mkdir();self.checked=[]
 def tearDown(self):self.tmp.cleanup()
 def run_case(self,replies,mode='fixed',passed=False,clock=None,probe=None):
  fake=Fake(replies)
  def check(code,version,remaining):self.checked.append(code);return {'passed':passed,'feedback':'public failure'}
  out=run(fake,[{'role':'system','content':'system'},{'role':'user','content':'task'}],mode,self.root/'run',self.ws,check,probe or (lambda code,timeout:{'ok':True}),clock=clock)
  return out,fake
 def test_three_versions_fixed(self):
  r,f=self.run_case([response('```python\nx=1\n```')]*3);self.assertEqual(r['n_versions'],3);self.assertEqual(r['outcome'],'version_budget_exhausted')
 def test_three_versions_react(self):
  r,f=self.run_case([response(calls=[call('public_check',{'code':'x=1'})])]*3,'react');self.assertEqual(r['n_versions'],3)
 def test_pass_stops_remaining_tools(self):
  r,f=self.run_case([response(calls=[call('public_check',{'code':'x=1'}),call('public_check',{'code':'x=2'},2)])],'react',True);self.assertEqual(len(self.checked),1);self.assertEqual(len(f.calls),1)
 def test_no_code_consumes_version(self):
  r,f=self.run_case([response('sorry')]*3);self.assertEqual(self.checked,[None]*3)
 def test_multiple_blocks_keep_existing_first_rule(self):
  r,f=self.run_case([response('```python\nx=1\n```\n```python\nx=2\n```')],passed=True);self.assertEqual(self.checked,['x=1\n']);self.assertEqual(r['versions'][0]['extraction']['blocks_found'],2)
 def test_token_cap_same_both_modes(self):
  for mode in ('fixed','react'):
   fake=Fake([response('no code',tokens=32768)]*3);p=self.root/mode
   r=run(fake,[],mode,p,self.ws,lambda c,v,t:{'passed':False,'feedback':'fail'},lambda c,t:{})
   self.assertEqual(r['output_tokens'],98304);self.assertEqual([x['max_tokens'] for x in fake.calls],[32768]*3)
 def test_response_above_cap_is_not_executed(self):
  r,f=self.run_case([response('```python\nx=1\n```',tokens=32769)]);self.assertEqual(r['outcome'],'token_contract_error');self.assertFalse(self.checked)
 def test_probe_seventh_denied(self):
  calls=[call('probe',{'code':'print(1)'},i) for i in range(7)]+[call('stop',{},8)]
  r,f=self.run_case([response(calls=calls)],'react');self.assertEqual(r['n_probes'],6);self.assertIn('probe_budget_exhausted',json.dumps(r['events']))
 def test_timeout_before_call(self):
  times=iter([0,2701,2701]);r,f=self.run_case([],clock=lambda:next(times,2701));self.assertEqual(r['outcome'],'wall_timeout');self.assertFalse(f.calls)
 def test_timeout_after_call_never_evaluates(self):
  times=iter([0,0,2701,2701]);r,f=self.run_case([response('```python\nx=1\n```',tokens=100)],clock=lambda:next(times,2701));self.assertFalse(self.checked);self.assertEqual(r['output_tokens'],100)
 def test_malformed_tool_envelopes_keep_final_record(self):
  malformed=[[None],{'id':'bad'},'bad',[{'id':'x','type':'function','function':'bad'}]]
  for i,calls in enumerate(malformed):
   fake=Fake([response(calls=calls)]);directory=self.root/f'malformed{i}'
   r=run(fake,[],'react',directory,self.ws,lambda c,v,t:self.fail('must not evaluate'),lambda c,t:self.fail('must not probe'))
   self.assertEqual(r['outcome'],'malformed_tool_calls');self.assertTrue((directory/'trajectory.json').exists());self.assertTrue((directory/'call_000_response.json').exists())
 def test_stop_without_code(self):
  r,f=self.run_case([response(calls=[call('stop',{'reason':'finished'})])],'react');self.assertEqual(r['n_versions'],0)
 def test_malformed_code_tool_still_consumes_version(self):
  r,f=self.run_case([response(calls=[call('public_check',{'code':17})])]*3,'react');self.assertEqual(r['n_versions'],3);self.assertEqual(self.checked,[None]*3)
 def test_path_escape_and_private_denied(self):
  (self.ws/'a.txt').write_text('ok');self.assertEqual(read_file(self.ws,'a.txt'),'ok')
  for p in ('../secret','evaluator_only/a','stage2_sealed/x','.env',str(self.ws/'a.txt')):
   with self.assertRaises(ValueError):read_file(self.ws,p)
 def test_symlink_escape_denied(self):
  outside=self.root/'secret.txt';outside.write_text('secret')
  try:(self.ws/'link.txt').symlink_to(outside)
  except OSError:self.skipTest('OS symlink privilege unavailable')
  with self.assertRaises(ValueError):read_file(self.ws,'link.txt')
 def test_missing_usage_fails_closed(self):
  r,f=self.run_case([{'choices':[{'message':{'content':'code'}}]}]);self.assertEqual(r['outcome'],'usage_missing');self.assertFalse(self.checked)
 def test_resolved_link_target_outside_is_denied_without_os_privilege(self):
  outside=self.root/'outside.txt';outside.write_text('private');original=Path.resolve
  def resolution(p,*a,**k):return outside if p.name=='junction.txt' else original(p,*a,**k)
  with patch.object(Path,'resolve',resolution):
   with self.assertRaises(ValueError):read_file(self.ws,'junction.txt')
if __name__=='__main__':unittest.main()
