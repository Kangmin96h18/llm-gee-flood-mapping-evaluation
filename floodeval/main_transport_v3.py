"""B26: one counted/reserved record per attempt, no implicit client retries."""
import datetime,email.utils,json,time,urllib.error
from decimal import Decimal,InvalidOperation
from pathlib import Path

class TransportStop(BaseException):
 def __init__(self,code,detail):self.code=code;self.detail=detail;super().__init__(code+': '+detail)
class ResponseReadFailure(Exception):
 def __init__(self,status,body):self.status=status;self.body=body;super().__init__('response body read failed; no automatic retry')
def write(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def stamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def retry_after(headers):
 value=next((v for k,v in headers.items() if k.lower()=='retry-after'),None)
 if value is None:return 0
 try:return max(0,float(value))
 except (ValueError,TypeError):
  try:return max(0,(email.utils.parsedate_to_datetime(value)-datetime.datetime.now(datetime.timezone.utc)).total_seconds())
  except (TypeError,ValueError,OverflowError):return 0

class Transport:
 def __init__(self,directory,send,*,cap='10',known='0',unknown='0',sleep=time.sleep,clock=time.monotonic,before_attempt=None):
  self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
  if any(self.directory.iterdir()):raise ValueError('refusing to reset ledger')
  self.cap=Decimal(cap);self.total=Decimal(known);self.unknown=Decimal(unknown)
  if not all(x.is_finite() and x>=0 for x in (self.cap,self.total,self.unknown)) or self.total+self.unknown>self.cap:raise ValueError('invalid initial accounting')
  self.before_attempt=before_attempt;self.send=send;self.sleep=sleep;self.clock=clock;self.n=0;self.stopped=None;self.pending={}
  write(self.directory/'initial.json',dict(utc=stamp(),known_usd=str(self.total),unknown_bound_usd=str(self.unknown),cap_usd=str(self.cap)))
 def halt(self,code,detail):
  self.stopped=code;raise TransportStop(code,detail)
 def complete(self,body,*,timeout,worst,context):
  started=self.clock();failures=[];worst=Decimal(worst)
  if not worst.is_finite() or worst<=0:self.halt('BUDGET_STOP','invalid reservation')
  for attempt in range(1,4):
   if self.before_attempt:self.before_attempt('before_provider_attempt')
   left=timeout-(self.clock()-started)
   if left<=0:self.halt('WALL_DEADLINE','no time for transport attempt')
   if self.total+self.unknown+worst>self.cap or self.total+self.unknown>=self.cap:self.halt('BUDGET_STOP','full unchanged request reservation exceeds available cap')
   self.n+=1;p=self.directory/f'{self.n:03d}';before=self.clock()
   write(str(p)+'_before.json',dict(utc=stamp(),attempt=attempt,request_number=self.n,context=context,known_usd=str(self.total),unknown_bound_usd=str(self.unknown),reserved_worst_usd=str(worst)))
   write(str(p)+'_request.json',body)
   write(str(p)+'_network.json',dict(utc=stamp(),destination='openrouter.ai',method='POST',path='/api/v1/chat/completions',expected=True,request_headers_logged=False))
   # Hold the whole attempt before any external work; even malformed JSON or
   # evidence-write exceptions cannot make an incurred request disappear.
   self.unknown+=worst
   status=None;headers={};raw={};error_type=None;content=b''
   try:status,content,headers=self.send(body,min(left,600))
   except BaseException as exc:
    error_type=type(exc).__name__
    timed_out=isinstance(exc,TimeoutError) or isinstance(exc,urllib.error.URLError) and isinstance(exc.reason,TimeoutError)
    if isinstance(exc,ResponseReadFailure):
     with Path(str(p)+'_error_body.txt').open('x',encoding='utf-8') as f:f.write(exc.body)
    write(str(p)+'_after.json',dict(utc=stamp(),status='TRANSPORT_FAILURE',http_status=getattr(exc,'status',None),type=error_type,elapsed_seconds=self.clock()-before,reserved_unknown_usd=str(worst),unknown_bound_usd=str(self.unknown),known_usd=str(self.total)))
    failures.append(dict(attempt=attempt,type=error_type,status=None,completion_tokens_received=0))
    if isinstance(exc,TransportStop):self.halt(exc.code,exc.detail)
    if not timed_out:self.halt('TRANSPORT_NONRETRYABLE',error_type)
    eligible=True
   else:
    if isinstance(content,bytes):content=content.decode('utf-8',errors='replace')
    valid_json=True
    try:
     raw=json.loads(content)
     json.dumps(raw,allow_nan=False)  # Reject Python's permissive NaN/Infinity parse.
    except (ValueError,TypeError):raw={};valid_json=False
    success=status==200 and valid_json and isinstance(raw,dict) and 'error' not in raw
    with Path(str(p)+('_response_body.txt' if success else '_error_body.txt')).open('x',encoding='utf-8') as f:f.write(content)
    if not isinstance(raw,dict):raw={}
    write(str(p)+'_response.json',raw)
    usage=raw.get('usage') or {};cost=usage.get('cost') if isinstance(usage,dict) else None
    cost_valid=False
    if cost is not None and not isinstance(cost,bool):
     try:cost=Decimal(str(cost));cost_valid=cost.is_finite() and cost>=0
     except (InvalidOperation,ValueError):pass
    if cost_valid:self.total+=cost;self.unknown-=worst
    row=dict(utc=stamp(),status='ACCOUNTED' if cost_valid else 'UNKNOWN_COST_HELD',http_status=status,attempt=attempt,elapsed_seconds=self.clock()-before,usage=usage,actual_usd=str(cost) if cost_valid else None,reserved_unknown_usd='0' if cost_valid else str(worst),known_usd=str(self.total),unknown_bound_usd=str(self.unknown),reserved_worst_usd=str(worst))
    write(str(p)+'_after.json',row)
    if not valid_json:self.halt('COST_RECORD_ANOMALY','malformed or nonfinite response JSON; raw body and full reservation retained')
    if (cost is not None and not cost_valid) or (cost_valid and cost>worst) or self.total+self.unknown>=self.cap:self.halt('COST_RECORD_ANOMALY','invalid cost, exceeded reservation or reached cap')
    if success:
     if not cost_valid:self.halt('COST_RECORD_ANOMALY','success without valid actual cost')
     return dict(raw,_transport_attempts=attempt,_transport_failures=failures)
    used=usage.get('completion_tokens') if isinstance(usage,dict) else None
    completion_evidence=any(isinstance(choice,dict) and any(isinstance(choice.get(part),dict) and any(choice[part].get(k) for k in ('content','reasoning','reasoning_details','tool_calls')) for part in ('message','delta')) for choice in (raw.get('choices') or []) if isinstance(raw.get('choices'),list))
    no_completion=(used is None or type(used)==int and used==0) and not completion_evidence
    eligible=(status==429 or isinstance(status,int) and 500<=status<=599) and no_completion
    failures.append(dict(attempt=attempt,type='HTTPError',status=status,completion_tokens=used))
    if not eligible:self.halt('HTTP_NONRETRYABLE',f'HTTP {status}; completion_tokens={used}; body saved')
   if attempt==3:self.halt('TRANSPORT_RETRIES_EXHAUSTED','initial attempt plus two retries exhausted')
   if self.before_attempt:self.before_attempt('before_retry_wait')
   delay=max(2**attempt,retry_after(headers))
   if delay>=timeout-(self.clock()-started):self.halt('WALL_DEADLINE','retry delay exceeds remaining activity time')
   write(str(p)+'_retry.json',dict(utc=stamp(),delay_seconds=delay,next_attempt=attempt+1,request_unchanged=True))
   self.sleep(delay)

class Client:
 """Same registered request body as v1, with retries owned only by Transport."""
 def __init__(self,spec,transport):self.spec=spec;self.transport=transport
 def complete(self,*,messages,tools,max_tokens,timeout):
  if self.spec.provider!='openrouter' or not 0<max_tokens<=32768:raise ValueError('invalid registered client request')
  body=dict(model=self.spec.model,messages=messages,max_tokens=max_tokens)
  if self.spec.temperature is not None:body['temperature']=self.spec.temperature
  if self.spec.reasoning:body['reasoning']=self.spec.reasoning
  body.update(self.spec.extra_body);body.update(messages=messages,max_tokens=max_tokens)
  if tools:body.update(tools=tools,tool_choice='auto',parallel_tool_calls=False)
  return self.transport(body,timeout)
