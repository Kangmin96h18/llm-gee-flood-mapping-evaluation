"""Main-study fixed/ReAct loop. No network client is constructed here."""
from __future__ import annotations
import hashlib,json,time,math
from pathlib import Path,PureWindowsPath
from floodeval.extract import extract_code
from floodeval.main_path_check_v2 import scan_source

BUDGET={'max_versions':3,'call_output_tokens':32768,'run_output_tokens':98304,'wall_seconds':2700,'probe_seconds':60,'max_probes':6,'feedback_max_chars':8000}
def _tool(name,description,properties,required=()):
 return {'type':'function','function':{'name':name,'description':description,'parameters':{'type':'object','properties':properties,'required':list(required),'additionalProperties':False}}}
TOOLS=[
 _tool('read_file','Read a relative UTF-8 file from the model-visible run workspace.',{'path':{'type':'string'}},['path']),
 _tool('probe','Run a read-only Earth Engine Python probe, at most 60 seconds; no exports or file access. At most 6 probes.',{'code':{'type':'string'}},['code']),
 _tool('public_check','Submit one complete Python program as raw source. Consumes one of 3 evaluated versions. A pass ends the run immediately.',{'code':{'type':'string'}},['code']),
 _tool('stop','Stop this run.',{'reason':{'type':'string'}})]

def _write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)

def read_file(root,path):
 if not isinstance(path,str) or not path:raise ValueError('relative path required')
 pure=PureWindowsPath(path);parts=[x.lower() for x in pure.parts]
 if pure.is_absolute() or pure.drive or Path(path).is_absolute() or any(x in ('..','evaluator_only','stage2_sealed','.env') or ':' in x for x in parts):raise ValueError('path outside model-visible workspace')
 root=Path(root).resolve();p=(root/path).resolve()
 if not p.is_relative_to(root) or not p.is_file():raise ValueError('path outside model-visible workspace')
 if p.stat().st_size>262144:raise ValueError('text read exceeds 256 KiB; request a smaller public file')
 return p.read_text(encoding='utf-8')

def history_message(message):
 result=json.loads(json.dumps(dict(message,role='assistant')))
 if result.get('content') in (None,'') and not result.get('tool_calls'):
  result['content']=''
  result.pop('reasoning',None);result.pop('reasoning_details',None)
 return result

def run(client,messages,mode,directory,workspace,public_check,probe,*,clock=None,identity=None,resume=None,stop_check=None):
 if mode not in ('fixed','react'):raise ValueError('unknown interaction mode')
 now=clock or time.monotonic;started=now();directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
 messages=json.loads(json.dumps(messages));versions=[];events=[];calls=[];tokens=0;probes=0;outcome=None
 active_before=0
 if resume is not None and resume.get('pending_operation'):raise ValueError('pending response/tool requires explicit reconciliation before resume')
 if resume is not None:
  state=json.loads(json.dumps(resume));versions=state['versions'];events=state['events'];calls=state['calls'];tokens=state['tokens'];probes=state['probes'];active_before=state['active_elapsed_seconds']
  if type(tokens)!=int or tokens<0 or tokens>BUDGET['run_output_tokens'] or not math.isfinite(active_before) or active_before<0:raise ValueError('invalid resume accounting')
  if len(versions)>BUDGET['max_versions'] or [v['index'] for v in versions]!=list(range(len(versions))):raise ValueError('invalid resume versions')
  if sum(c['usage']['completion_tokens'] for c in calls)!=tokens:raise ValueError('resume token evidence mismatch')
  if type(probes)!=int or not 0<=probes<=BUDGET['max_probes']:raise ValueError('invalid resume probe accounting')
  messages=[history_message(m) if m.get('role')=='assistant' else m for m in state['messages']]
  _write(directory/'resume_origin.json',state)
 def remaining():return BUDGET['wall_seconds']-active_before-(now()-started)
 def checkpoint():return dict(messages=messages,versions=versions,events=events,calls=calls,tokens=tokens,probes=probes,active_elapsed_seconds=active_before+now()-started)

 def boundary(stage,pending_operation=None):
  if stop_check is None:return
  try:stop_check(stage)
  except BaseException:
   _write(directory/'graceful_stop_state.json',dict(checkpoint(),stage=stage,pending_operation=pending_operation))
   raise

 def evaluate(code,extraction):
  nonlocal outcome
  if not isinstance(code,str):code=None
  if len(versions)>=BUDGET['max_versions']:outcome='version_budget_exhausted';return {'error':outcome}
  left=remaining()
  if left<=0:outcome='wall_timeout';return {'error':outcome}
  p=directory/f'v{len(versions)}';p.mkdir()
  if code is not None:(p/'code.py').write_text(code,encoding='utf-8',newline='')
  review=scan_source(code,workspace) if code is not None else None
  if review is not None:_write(p/'static_path_review.json',review)
  if review is not None and not review['passed']:
   outcome='static_path_review_failed'
   check={'passed':False,'executed':False,'method_review_passed':False,'reason':outcome,'feedback':'Method review failed: model source accesses paths outside the permitted workspace. This run is terminated.','static_path_review':str(p/'static_path_review.json')}
  else:
   try:
    boundary('before_public_check',{'version':len(versions),'path':str(p)})
    check=public_check(code,p,left)
   except Exception as exc:check={'passed':False,'feedback':f'Public execution failed: {type(exc).__name__}: {exc}'}
   except BaseException:
    if not (directory/'graceful_stop_state.json').exists():_write(directory/'graceful_stop_state.json',dict(checkpoint(),stage='interrupted_public_check',pending_operation={'version':len(versions),'path':str(p)}))
    raise
  _write(p/'public_check.json',check)
  row={'index':len(versions),'code_sha256':hashlib.sha256(code.encode()).hexdigest() if code is not None else None,'extraction':extraction,'public_passed':bool(check.get('passed')),'public_check':str(p/'public_check.json')}
  versions.append(row)
  if outcome=='static_path_review_failed':pass
  elif remaining()<=0:outcome='wall_timeout'
  elif check.get('passed'):outcome='public_checks_passed'
  elif len(versions)>=BUDGET['max_versions']:outcome='version_budget_exhausted'
  return {'passed':row['public_passed'],'feedback':str(check.get('feedback',''))[:BUDGET['feedback_max_chars']]}
 while outcome is None:
  boundary('before_model_request')
  left=remaining()
  if left<=0:outcome='wall_timeout';break
  if tokens>=BUDGET['run_output_tokens']:outcome='output_budget_exhausted';break
  cap=min(BUDGET['call_output_tokens'],BUDGET['run_output_tokens']-tokens)
  request={'messages':messages,'tools':TOOLS if mode=='react' else None,'max_tokens':cap,'timeout':left}
  _write(directory/f'call_{len(calls):03d}_request.json',request)
  _write(directory/f'call_{len(calls):03d}_resume_state.json',checkpoint())
  try:raw=client.complete(**request)
  except Exception as exc:
   events.append({'kind':'client_error','type':type(exc).__name__,'error':str(exc),'attempts':getattr(exc,'main_attempts',1),'transport_failures':getattr(exc,'main_transport_failures',[]),'usage_unavailable':True});outcome='client_error';break
  except BaseException:
   _write(directory/'interrupted_state.json',checkpoint());raise
  _write(directory/f'call_{len(calls):03d}_response.json',raw);calls.append({'usage':raw.get('usage'),'id':raw.get('id'),'provider':raw.get('provider'),'model':raw.get('model'),'attempts':raw.get('_transport_attempts',1),'transport_failures':raw.get('_transport_failures',[])})
  used=(raw.get('usage') or {}).get('completion_tokens')
  if type(used)!=int or used<0:outcome='usage_missing';break
  tokens+=used
  if used>cap:outcome='token_contract_error';break
  if remaining()<=0:outcome='wall_timeout';break
  try:message=raw['choices'][0]['message']
  except (KeyError,IndexError,TypeError):outcome='malformed_response';break
  if not isinstance(message,dict):outcome='malformed_response';break
  # Retain provider reasoning_details along with tool call IDs across turns.
  message=history_message(message);messages.append(message)
  boundary('after_model_response',{'response':str(directory/f'call_{len(calls)-1:03d}_response.json'),'tool_cursor':0})
  tool_calls=message.get('tool_calls') or []
  if mode=='react' and tool_calls:
   valid=(isinstance(tool_calls,list) and all(isinstance(tc,dict) and isinstance(tc.get('id'),str) and tc.get('type')=='function' and isinstance(tc.get('function'),dict) and isinstance(tc['function'].get('name'),str) and isinstance(tc['function'].get('arguments'),str) for tc in tool_calls))
   if not valid:outcome='malformed_tool_calls';break
   for tool_index,tc in enumerate(tool_calls):
    if outcome is not None:break
    boundary('before_tool',{'response':str(directory/f'call_{len(calls)-1:03d}_response.json'),'tool_cursor':tool_index})
    if remaining()<=0:outcome='wall_timeout';break
    name=(tc.get('function') or {}).get('name');result={}
    try:
     args=json.loads(tc['function']['arguments'])
     if not isinstance(args,dict):raise ValueError('tool arguments must be object')
     if name=='read_file':result={'text':read_file(workspace,args['path'])}
     elif name=='probe':
      if probes>=BUDGET['max_probes']:result={'error':'probe_budget_exhausted'}
      else:
       probes+=1;result=probe(args['code'],min(BUDGET['probe_seconds'],remaining()))
     elif name=='public_check':result=evaluate(args.get('code'),{'rule':'tool_argument','blocks_found':0})
     elif name=='stop':outcome='model_stopped';result={'stopped':True,'reason':args.get('reason','')}
     else:result={'error':'unknown_tool'}
    except Exception as exc:result={'error':type(exc).__name__+': '+str(exc)}
    except BaseException as exc:
     if not (directory/'graceful_stop_state.json').exists():
      _write(directory/'graceful_stop_state.json',dict(checkpoint(),stage='interrupted_tool',exception_type=type(exc).__name__,pending_operation={'response':str(directory/f'call_{len(calls)-1:03d}_response.json'),'tool_cursor':tool_index,'name':name}))
     raise
    event={'kind':'tool','name':name,'tool_call_id':tc.get('id'),'result':result};events.append(event)
    _write(directory/f'tool_{len(events):03d}.json',event)
    messages.append({'role':'tool','tool_call_id':tc.get('id',''),'content':json.dumps(result,ensure_ascii=False,allow_nan=False)})
   continue
  # Preserve the established first-python-block extraction rule for both modes.
  extraction=extract_code(message.get('content') or '')
  feedback=evaluate(extraction.code,{'rule':extraction.rule,'blocks_found':extraction.blocks_found})
  if outcome is None:messages.append({'role':'user','content':json.dumps(feedback,ensure_ascii=False)+'\nReturn a complete corrected program in one Python code block.'})
 record={'identity':identity or {},'mode':mode,'budget':BUDGET,'outcome':outcome,'n_versions':len(versions),'n_probes':probes,'output_tokens':tokens,'elapsed_seconds':active_before+now()-started,'versions':versions,'calls':calls,'events':events}
 record['method_review']={'static_path_failures':int(outcome=='static_path_review_failed'),'passed':False if outcome=='static_path_review_failed' else None,'scope':'static paths only; not full method review or OS isolation'}
 _write(directory/'trajectory.json',record);return record
