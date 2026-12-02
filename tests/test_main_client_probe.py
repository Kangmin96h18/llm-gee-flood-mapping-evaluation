import unittest,tempfile,subprocess
from pathlib import Path
from unittest.mock import patch
from floodeval.llm import ModelSpec,LLMError
from floodeval.main_client import OpenRouterToolsClient
from floodeval.main_probe import validate,execute_probe
from floodeval.main_run import TOOLS
class ClientProbeTests(unittest.TestCase):
 def test_live_disabled_without_key_lookup(self):
  c=OpenRouterToolsClient(ModelSpec('x','openrouter','x'))
  with self.assertRaisesRegex(RuntimeError,'LIVE_LLM_DISABLED'):c.complete(messages=[],tools=TOOLS,max_tokens=32768,timeout=60)
 def test_only_openrouter(self):
  with self.assertRaises(ValueError):OpenRouterToolsClient(ModelSpec('x','openai','x'))
 def test_one_identical_retry_on_verified_service_failure(self):
  seen=[]
  def transport(body,timeout):
   seen.append(body.copy())
   if len(seen)==1:raise LLMError('service unavailable',transient=True,status=503)
   return {'usage':{'completion_tokens':1}}
  client=OpenRouterToolsClient(ModelSpec('x','openrouter','x'),transport=transport,sleep=lambda _:None)
  raw=client.complete(messages=[],tools=TOOLS,max_tokens=100,timeout=60)
  self.assertEqual(seen[0],seen[1]);self.assertEqual(raw['_transport_attempts'],2)
 def test_nontransient_never_retried(self):
  seen=[]
  def transport(body,timeout):seen.append(body);raise LLMError('invalid request',transient=False,status=400)
  client=OpenRouterToolsClient(ModelSpec('x','openrouter','x'),transport=transport)
  with self.assertRaises(LLMError):client.complete(messages=[],tools=None,max_tokens=100,timeout=60)
  self.assertEqual(len(seen),1)
 def test_tool_envelope_and_reasoning_preserved(self):
  seen=[];spec=ModelSpec('x','openrouter','x',reasoning={'effort':'medium'},extra_body={'provider':{'order':['OpenAI'],'allow_fallbacks':False}})
  c=OpenRouterToolsClient(spec,transport=lambda body,timeout:seen.append(body) or {'ok':True})
  msg=[{'role':'assistant','reasoning_details':[{'type':'reasoning.encrypted','data':'opaque'}],'tool_calls':[]}]
  c.complete(messages=msg,tools=TOOLS,max_tokens=123,timeout=42)
  self.assertEqual(seen[0]['messages'],msg);self.assertEqual(seen[0]['tools'],TOOLS);self.assertEqual(seen[0]['max_tokens'],123);self.assertFalse(seen[0]['provider']['allow_fallbacks'])
 def test_read_only_probe_allowed(self):validate("import ee\nprint(ee.Image('a').select('VV').projection().getInfo())")
 def test_export_and_bypass_denied(self):
  for code in ["ee.batch.Export.image.toAsset()","ee.data.createAsset({})","ee.Image('a').getDownloadURL({})","open('a')","import os","getattr(ee,'data')","ee.Image.__globals__","eval('1')"]:
   with self.assertRaises(ValueError,msg=code):validate(code)
 def test_probe_timeout_and_prelaunch_registration(self):
  root=Path(__file__).resolve().parents[1]/'evaluator_only/_tmp_longrun_20261027';root.mkdir(exist_ok=True)
  with tempfile.TemporaryDirectory(dir=root) as tmp:
   registered=[]
   with patch('floodeval.main_probe.subprocess.run',side_effect=subprocess.TimeoutExpired('probe',60)) as proc:
    result=execute_probe('print(1)',Path(tmp)/'probe','python',600,before_gee_run=lambda p:registered.append(p))
   self.assertTrue(result['timeout']);self.assertEqual(len(registered),1);self.assertEqual(proc.call_args.kwargs['timeout'],60)
if __name__=='__main__':unittest.main()
