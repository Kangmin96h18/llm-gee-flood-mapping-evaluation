import ast,json,tempfile,unittest
from pathlib import Path
from floodeval import main_probe as old
try:
 from floodeval import main_probe_b27 as new
except ImportError:new=old

ADDED={'isinstance','sorted','reversed','round','any','all','set','map','filter','divmod','pow','repr','Exception','ValueError','TypeError','KeyError','IndexError','ZeroDivisionError'}
FORBIDDEN=['getattr','setattr','type','object','vars','globals','locals','eval','exec','compile','open','__import__','hasattr']
class ProbeB27(unittest.TestCase):
 def test_exact_strict_superset(self):
  self.assertEqual(set(new.SAFE_BUILTINS),set(old.SAFE_BUILTINS)|ADDED)
  self.assertLess(set(old.SAFE_BUILTINS),set(new.SAFE_BUILTINS))
  for k,v in old.SAFE_BUILTINS.items():self.assertIs(new.SAFE_BUILTINS[k],v)
 def test_attribute_allowlist_identical(self):self.assertEqual(new.ATTRS,old.ATTRS)
 def test_each_new_function_executes(self):
  expressions={'isinstance':('isinstance(3,int)',True),'sorted':('sorted([3,1,2])',[1,2,3]),'reversed':('list(reversed([1,2]))',[2,1]),'round':('round(1.25,1)',1.2),'any':('any([0,1])',True),'all':('all([1,2])',True),'set':('len(set([1,1,2]))',2),'map':('list(map(lambda x:x+1,[1,2]))',[2,3]),'filter':('list(filter(lambda x:x>1,[1,2]))',[2]),'divmod':('divmod(7,3)',(2,1)),'pow':('pow(2,3)',8),'repr':('repr([1])','[1]')}
  for name,(expression,expected) in expressions.items():
   with self.subTest(name=name):
    scope={'__builtins__':dict(new.SAFE_BUILTINS)}
    exec(compile(new.validate('result='+expression),'<probe>','exec'),scope,scope)
    self.assertEqual(scope['result'],expected)
 def test_each_new_exception_usable(self):
  for name in sorted(ADDED-{'isinstance','sorted','reversed','round','any','all','set','map','filter','divmod','pow','repr'}):
   with self.subTest(name=name):
    scope={'__builtins__':dict(new.SAFE_BUILTINS)}
    code=f"try:\n raise {name}('x')\nexcept {name}:\n result=1"
    exec(compile(new.validate(code),'<probe>','exec'),scope,scope)
    self.assertEqual(scope['result'],1)
 def test_banned_names_clear_complete_list(self):
  for name in FORBIDDEN:
   with self.subTest(name=name),self.assertRaises(ValueError) as e:new.validate(name+'()')
   self.assertEqual(str(e.exception),f'probe builtin not allowed: {name}; allowed builtins: {sorted(new.SAFE_BUILTINS)}')
 def test_unsupported_builtin_has_clear_runtime_feedback(self):
  self.assertTrue(hasattr(new,'execute_source'))
  with self.assertRaises(ValueError) as e:new.execute_source('next([])',{},'<probe>')
  self.assertIn('probe builtin not allowed: next;',str(e.exception));self.assertIn(str(sorted(new.SAFE_BUILTINS)),str(e.exception))
 def test_old_security_rejections_still_reject(self):
  for code in ['import os','import pathlib','import numpy','ee.batch.Export.image.toDrive()','x.__class__','ee.Initialize()']:
   with self.subTest(code=code),self.assertRaises(ValueError):new.validate(code)

class StopSignals(unittest.TestCase):
 def test_flag_is_monotonic_and_never_deleted(self):
  from floodeval.main_stop_signal import StopSignal,StopRequested
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'STOP_REQUESTED';signal=StopSignal(p);signal.check('before')
   p.write_text('test stop')
   with self.assertRaises(StopRequested):signal.check('after')
   self.assertTrue(p.exists());p.unlink()
   with self.assertRaises(StopRequested):signal.check('later')
 def test_stop_after_response_preserves_response_tokens_and_no_tool(self):
  from floodeval.main_run_v3 import run
  from floodeval.main_stop_signal import StopSignal,StopRequested
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);flag=p/'STOP_REQUESTED';signal=StopSignal(flag)
   class Fake:
    def complete(self,**kw):
     flag.write_text('stop during request')
     return dict(usage={'completion_tokens':7},choices=[dict(message=dict(content='```python\nx=1\n```'))])
   with self.assertRaises(StopRequested):run(Fake(),[],'fixed',p/'run',p,lambda *a:self.fail('no tool after stop'),lambda *a:self.fail('no probe'),stop_check=signal.check)
   self.assertTrue((p/'run/call_000_response.json').exists())
   state=json.loads((p/'run/graceful_stop_state.json').read_text());self.assertEqual(state['tokens'],7);self.assertEqual(state['stage'],'after_model_response')
 def test_stop_before_transport_retry_keeps_attempt_accounting(self):
  from floodeval.main_transport_v3 import Transport
  from floodeval.main_stop_signal import StopSignal,StopRequested
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);flag=p/'STOP_REQUESTED';signal=StopSignal(flag);calls=[]
   def send(*a):calls.append(1);flag.write_text('stop');return 429,b'{"error":{}}',{}
   t=Transport(p/'spend',send,before_attempt=signal.check,sleep=lambda x:None)
   with self.assertRaises(StopRequested):t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(len(calls),1);self.assertEqual(str(t.unknown),'0.2');self.assertTrue((p/'spend/001_after.json').exists())
 def test_initial_stop_makes_no_request(self):
  from floodeval.main_run_v3 import run
  from floodeval.main_stop_signal import StopSignal,StopRequested
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);flag=p/'STOP_REQUESTED';flag.touch();signal=StopSignal(flag)
   class Fake:
    def complete(self,**kw):raise AssertionError('must not request')
   with self.assertRaises(StopRequested):run(Fake(),[],'fixed',p/'run',p,lambda *a:None,lambda *a:None,stop_check=signal.check)
   self.assertFalse((p/'run/call_000_request.json').exists())
 def test_tool_text_and_budgets_identical(self):
  from floodeval import main_run_v2,main_run_v3
  self.assertEqual(main_run_v2.TOOLS,main_run_v3.TOOLS);self.assertEqual(main_run_v2.BUDGET,main_run_v3.BUDGET)
 def test_flag_after_completed_pass_does_not_erase_finished_version(self):
  from floodeval.main_run_v3 import run
  from floodeval.main_stop_signal import StopSignal
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);flag=p/'flag';signal=StopSignal(flag)
   class Fake:
    def complete(self,**kw):return dict(usage={'completion_tokens':3},choices=[dict(message=dict(content=None,tool_calls=[dict(id='a',type='function',function=dict(name='public_check',arguments=json.dumps({'code':'x=1'}))),dict(id='b',type='function',function=dict(name='probe',arguments='{}'))]))])
   def check(*a):flag.touch();return {'passed':True,'feedback':'pass'}
   r=run(Fake(),[],'react',p/'run',p,check,lambda *a:self.fail('no extra tool'),stop_check=signal.check)
   self.assertEqual(r['outcome'],'public_checks_passed');self.assertEqual(r['n_versions'],1)
 def test_stop_inside_probe_callback_keeps_cursor_and_probe_count(self):
  from floodeval.main_run_v3 import run
  from floodeval.main_stop_signal import StopRequested
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)
   class Fake:
    def complete(self,**kw):return dict(usage={'completion_tokens':3},choices=[dict(message=dict(content=None,tool_calls=[dict(id='p',type='function',function=dict(name='probe',arguments=json.dumps({'code':'print(1)'})))]))])
   def probe(*a):raise StopRequested(p/'flag','before_probe')
   with self.assertRaises(StopRequested):run(Fake(),[],'react',p/'run',p,lambda *a:self.fail('no evaluation'),probe)
   state=json.loads((p/'run/graceful_stop_state.json').read_text())
   self.assertEqual(state['probes'],1);self.assertEqual(state['pending_operation']['tool_cursor'],0);self.assertEqual(state['pending_operation']['name'],'probe')
if __name__=='__main__':unittest.main()
