"""Scripted wire-format responses; never makes a model API call."""
import json
class ScriptedClient:
 def __init__(self,responses):self.responses=list(responses);self.requests=[]
 def complete(self,**request):
  self.requests.append(json.loads(json.dumps(request)))
  if not self.responses:raise RuntimeError('mock response queue exhausted')
  return self.responses.pop(0)
def code_response(code,react=False):
 message={'role':'assistant','content':None if react else '```python\n'+code+'\n```'}
 if react:message['tool_calls']=[{'id':'mock_submit_1','type':'function','function':{'name':'public_check','arguments':json.dumps({'code':code})}}]
 return {'id':'MOCK_REFERENCE_CONTROL','model':'scripted-reference-control','provider':'mock','choices':[{'message':message,'finish_reason':'tool_calls' if react else 'stop'}],'usage':{'prompt_tokens':0,'completion_tokens':0},'simulation':True,'token_usage_note':'zero API tokens: scripted response; not an estimate of real tokenization'}
