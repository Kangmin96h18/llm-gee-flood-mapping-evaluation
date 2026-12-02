"""OpenRouter-only conversation adapter. Live calls are disabled by default."""
import json,os,urllib.request,urllib.error,time
from floodeval.main_run import BUDGET
from floodeval.http_credentials import bearer_headers
from floodeval.llm import LLMError,TRANSIENT_STATUS
class OpenRouterToolsClient:
 def __init__(self,spec,*,transport=None,allow_live=False,sleep=time.sleep,clock=time.monotonic):
  if spec.provider!='openrouter':raise ValueError('main study supports OpenRouter only')
  self.spec=spec;self.transport=transport;self.allow_live=allow_live;self.sleep=sleep;self.clock=clock
 def complete(self,*,messages,tools,max_tokens,timeout):
  if self.transport is None and not self.allow_live:raise RuntimeError('LIVE_LLM_DISABLED: user review and separate authorization required')
  if not 0<max_tokens<=32768:raise ValueError('invalid output cap')
  body={'model':self.spec.model,'messages':messages,'max_tokens':max_tokens}
  if self.spec.temperature is not None:body['temperature']=self.spec.temperature
  if self.spec.reasoning:body['reasoning']=self.spec.reasoning
  body.update(self.spec.extra_body)
  # Budget/messages cannot be overwritten by provider extensions.
  body.update(messages=messages,max_tokens=max_tokens)
  if tools:body.update(tools=tools,tool_choice='auto',parallel_tool_calls=False)
  started=self.clock();failures=[]
  for attempt in (1,2):
   remaining=timeout-(self.clock()-started)
   if remaining<=0:raise TimeoutError('run deadline before model request')
   try:
    result=self.transport(body,remaining) if self.transport is not None else self._live(body,remaining)
    result=dict(result);result['_transport_attempts']=attempt;result['_transport_failures']=failures;return result
   except (LLMError,urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as exc:
    transient=exc.transient if isinstance(exc,LLMError) else exc.code in TRANSIENT_STATUS if isinstance(exc,urllib.error.HTTPError) else True
    failures.append({'type':type(exc).__name__,'status':getattr(exc,'status',getattr(exc,'code',None)),'transient':transient,'usage_unavailable':True})
    if not transient or attempt==2:
     exc.main_attempts=attempt;exc.main_transport_failures=failures
     raise
    delay=min(5,max(0,timeout-(self.clock()-started)));self.sleep(delay)
 def _live(self,body,timeout):
  key=os.environ.get(self.spec.api_key_env or 'OPENROUTER_API_KEY')
  if not key:raise RuntimeError('missing OpenRouter key')
  url='https://openrouter.ai/api/v1/chat/completions'
  req=urllib.request.Request(url,json.dumps(body).encode(),{**bearer_headers(key), 'Content-Type': 'application/json'},method='POST')
  with urllib.request.urlopen(req,timeout=min(timeout,600)) as response:return json.load(response)
