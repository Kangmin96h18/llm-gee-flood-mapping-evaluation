"""Calibration-only spend guard; does not change scientific/token budgets."""
import datetime,json
from decimal import Decimal,InvalidOperation
from pathlib import Path
class BudgetStop(RuntimeError):pass
def _write(path,value):
 with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
class BudgetLedger:
 def __init__(self,directory,cap='30'):
  self.directory=Path(directory);self.directory.mkdir(parents=True,exist_ok=True)
  if list(self.directory.glob('*_before.json')):raise BudgetStop('refusing to reset an existing spend ledger')
  self.cap=Decimal(cap);self.total=Decimal('0');self.stopped=None;self.n=0;self.pending={}
 def reserve(self,worst,context):
  worst=Decimal(worst)
  if self.stopped:raise BudgetStop(self.stopped)
  if not worst.is_finite() or worst<=0:raise BudgetStop('invalid reservation')
  if self.pending:raise BudgetStop('previous cost unresolved')
  if self.total+worst>self.cap or self.total>=self.cap:
   self.stopped='insufficient balance for full unchanged request budget';raise BudgetStop(self.stopped)
  self.n+=1;p=self.directory/f'{self.n:03d}';self.pending[str(p)]=worst
  _write(str(p)+'_before.json',dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),actual_usd_so_far=str(self.total),reserved_worst_usd=str(worst),context=context))
  return p
 def complete(self,p,response,elapsed):
  usage=response.get('usage') or {};cost=usage.get('cost');worst=self.pending.pop(str(p))
  try:cost=Decimal(str(cost));valid=cost.is_finite() and cost>=0
  except (InvalidOperation,ValueError):valid=False
  if not valid:
   self.stopped='actual cost unavailable; batch stopped conservatively'
   _write(str(p)+'_after.json',dict(status='UNKNOWN_COST_STOP',elapsed_seconds=elapsed,usage=usage,known_actual_usd=str(self.total),reserved_unknown_usd=str(worst)))
   raise BudgetStop(self.stopped)
  self.total+=cost
  _write(str(p)+'_after.json',dict(status='ACCOUNTED',elapsed_seconds=elapsed,id=response.get('id'),provider=response.get('provider'),model=response.get('model'),usage=usage,actual_usd=str(cost),cumulative_actual_usd=str(self.total),reserved_worst_usd=str(worst)))
  if cost>worst or self.total>=self.cap:self.stopped='actual cap reached or reservation exceeded'
 def failed(self,p,error_type,elapsed,status=None):
  worst=self.pending.pop(str(p));self.stopped='request failed with unknown billing; no automatic retry'
  _write(str(p)+'_after.json',dict(status='UNKNOWN_COST_STOP',error_type=error_type,http_status=status,elapsed_seconds=elapsed,known_actual_usd=str(self.total),reserved_unknown_usd=str(worst)))
  raise BudgetStop(self.stopped)

def reservation(body,metadata,pinned):
 endpoints=[x for x in metadata['data']['endpoints'] if x['provider_name'] in pinned]
 if not endpoints:raise BudgetStop('registered provider absent from metadata')
 # Text-only JSON byte length bounds byte-tokenized content; extra 4096 tokens
 # per message/tool reserve chat envelopes. Take every provider tier/override,
 # plus cache-write pricing, never choose the cheapest observed endpoint.
 encoded=len(json.dumps(body,ensure_ascii=False).encode('utf-8'))
 input_bound=encoded+4096*(1+len(body.get('messages',[]))+len(body.get('tools',[])))
 bounds=[]
 for e in endpoints:
  prices=[e['pricing'],*e['pricing'].get('overrides',[])]
  inp=max(Decimal(str(p.get(k,0))) for p in prices for k in ('prompt','input_cache_read','input_cache_write','input_cache_write_1h'))
  out=max(Decimal(str(p.get(k,0))) for p in prices for k in ('completion','internal_reasoning'))
  request=max(Decimal(str(p.get('request',0))) for p in prices)
  bounds.append(Decimal(min(e['context_length'],input_bound))*inp+Decimal(body['max_tokens'])*out+request)
 return max(bounds)*Decimal('1.10')+Decimal('.01')
