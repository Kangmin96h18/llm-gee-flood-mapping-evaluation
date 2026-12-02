import copy,io,json,tempfile,unittest,urllib.error
from pathlib import Path
from unittest.mock import patch
try:
 from floodeval.main_run_v2 import run,history_message
except ImportError:
 from floodeval.main_run import run
 def history_message(m):return dict(m,role='assistant')

class HistoryTests(unittest.TestCase):
 def test_empty_history_normalized_raw_preserved(self):
  for content in (None,''):
   raw=dict(content=content,reasoning='private',reasoning_details=[{'text':'private'}],refusal=None)
   before=copy.deepcopy(raw);h=history_message(raw)
   self.assertEqual(h,dict(role='assistant',content='',refusal=None));self.assertEqual(raw,before)
 def test_other_messages_unchanged(self):
  for m in [dict(content='text',reasoning='r'),dict(content=None,tool_calls=[{'id':'a'}],reasoning_details=[1]),dict(content=' ',reasoning='r')]:
   self.assertEqual(history_message(m),dict(m,role='assistant'))
 def test_resume_keeps_tokens_version_and_active_time(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);ws=root/'ws';ws.mkdir();seen=[]
   class Client:
    def complete(self,**kw):
     seen.append(kw)
     return {'choices':[{'message':{'content':'```python\nx=1\n```'}}],'usage':{'completion_tokens':2}}
   state=dict(messages=[dict(role='user',content='x'),dict(role='assistant',content=None,reasoning='old')],versions=[dict(index=0,public_passed=False,public_check='old',extraction={'rule':'no_code'})],events=[],calls=[dict(usage={'completion_tokens':32768})],tokens=32768,probes=0,active_elapsed_seconds=456.93201310001314)
   result=run(Client(),[],'react',root/'out',ws,lambda *a:{'passed':True},lambda *a:None,resume=state,clock=lambda:10)
   self.assertEqual(result['n_versions'],2);self.assertEqual(result['output_tokens'],32770)
   self.assertEqual(result['elapsed_seconds'],state['active_elapsed_seconds'])
   self.assertEqual(seen[0]['max_tokens'],32768);self.assertAlmostEqual(seen[0]['timeout'],2243.067986899987)
   self.assertEqual(seen[0]['messages'][1],dict(role='assistant',content=''))
   self.assertTrue((root/'out/call_001_request.json').exists());self.assertFalse((root/'out/v0').exists())
 def test_interrupted_call_checkpoint(self):
  class Stop(BaseException):pass
  class Client:
   def complete(self,**kw):raise Stop()
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/'out'
   with self.assertRaises(Stop):run(Client(),[dict(role='user',content='x')],'fixed',p,Path(d),lambda *a:None,lambda *a:None,clock=lambda:10)
   state=json.loads((p/'interrupted_state.json').read_text())
   self.assertEqual(state['tokens'],0);self.assertEqual(state['versions'],[])

class TransportTests(unittest.TestCase):
 def transport(self,d,send,cap='10',seed='0',unknown='0'):
  from floodeval.main_transport_v2 import Transport
  return Transport(Path(d)/'spend',send,cap=cap,known=seed,unknown=unknown,sleep=lambda t:self.waits.append(t),clock=lambda:0)
 def setUp(self):self.waits=[]
 def test_retries_recorded_and_reserved(self):
  for status in (429,500,503):
   with self.subTest(status=status),tempfile.TemporaryDirectory() as d:
    calls=[]
    def send(body,timeout):
     calls.append(copy.deepcopy(body))
     return (status,b'{"error":{"message":"temporary"}}',{}) if len(calls)<3 else (200,b'{"usage":{"cost":0.1,"completion_tokens":1}}',{})
    t=self.transport(d,send);r=t.complete({'a':1},timeout=100,worst='.2',context={})
    self.assertEqual(len(calls),3);self.assertTrue(all(x==calls[0] for x in calls))
    self.assertEqual(str(t.unknown),'0.4');self.assertEqual(str(t.total),'0.1');self.assertEqual(r['_transport_attempts'],3)
    self.assertTrue((Path(d)/'spend/001_error_body.txt').exists())
 def test_400_stops_and_saves_body(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   calls=[]
   def send(*a):calls.append(1);return 400,b'{"error":{"message":"required content"}}',{}
   t=self.transport(d,send)
   with self.assertRaises(TransportStop) as e:t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(e.exception.code,'HTTP_NONRETRYABLE');self.assertEqual(len(calls),1)
   self.assertIn('required content',(Path(d)/'spend/001_error_body.txt').read_text())
 def test_completion_tokens_prevent_retry(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   t=self.transport(d,lambda *a:(500,b'{"usage":{"completion_tokens":1,"cost":0.1},"error":{}}',{}))
   with self.assertRaises(TransportStop):t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(t.n,1)
 def test_timeout_max_two_retries(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   def send(*a):raise TimeoutError()
   t=self.transport(d,send)
   with self.assertRaises(TransportStop):t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(t.n,3);self.assertEqual(self.waits,[2,4]);self.assertEqual(str(t.unknown),'0.6')
 def test_cap_counts_unknown_and_initial_spend(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   t=self.transport(d,lambda *a:self.fail('must not send'),cap='10',seed='8',unknown='1.9')
   with self.assertRaises(TransportStop):t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(t.n,0)
 def test_no_retry_other_connection_error(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   def send(*a):raise urllib.error.URLError('DNS failure')
   t=self.transport(d,send)
   with self.assertRaises(TransportStop):t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(t.n,1)
 def test_retry_after_respects_deadline(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   t=self.transport(d,lambda *a:(429,b'{}',{'Retry-After':'120'}))
   with self.assertRaises(TransportStop):t.complete({},timeout=60,worst='.2',context={})
   self.assertEqual(t.n,1);self.assertEqual(self.waits,[])
 def test_redirect_stop_still_records_reserved_attempt(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   def send(*a):raise TransportStop('UNEXPECTED_NETWORK','redirect blocked')
   t=self.transport(d,send)
   with self.assertRaises(TransportStop) as e:t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(e.exception.code,'UNEXPECTED_NETWORK');self.assertEqual(str(t.unknown),'0.2')
   self.assertTrue((Path(d)/'spend/001_after.json').exists())
 def test_visible_completion_without_usage_prevents_retry(self):
  from floodeval.main_transport_v2 import TransportStop
  with tempfile.TemporaryDirectory() as d:
   t=self.transport(d,lambda *a:(500,b'{"error":{},"choices":[{"message":{"content":"partial output"}}]}',{}))
   with self.assertRaises(TransportStop):t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(t.n,1)
 def test_partial_body_failure_saved_not_retried(self):
  from floodeval.main_transport_v2 import TransportStop,ResponseReadFailure
  with tempfile.TemporaryDirectory() as d:
   def send(*a):raise ResponseReadFailure(200,'partial body')
   t=self.transport(d,send)
   with self.assertRaises(TransportStop):t.complete({},timeout=100,worst='.2',context={})
   self.assertEqual(t.n,1);self.assertEqual((Path(d)/'spend/001_error_body.txt').read_text(),'partial body')
 def test_nonfinite_provider_json_keeps_reservation_and_after_record(self):
  from floodeval.main_transport_v2 import TransportStop
  for status in (200,429,503):
   with self.subTest(status=status),tempfile.TemporaryDirectory() as d:
    t=self.transport(d,lambda *a:(status,b'{"usage":{"cost":NaN}}',{}))
    with self.assertRaises(TransportStop) as e:t.complete({},timeout=100,worst='.2',context={})
    self.assertEqual(e.exception.code,'COST_RECORD_ANOMALY');self.assertEqual(str(t.unknown),'0.2');self.assertEqual(t.n,1)
    self.assertTrue((Path(d)/'spend/001_after.json').exists())

if __name__=='__main__':unittest.main()
