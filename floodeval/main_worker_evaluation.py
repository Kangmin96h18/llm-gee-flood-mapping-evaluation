"""Private-parent adapters over unchanged numerical checks and B6 Probe rules."""
import copy,hashlib,json,time,types,shutil
from pathlib import Path
from floodeval.main_worker_session import run_session,send_json,recv_json
from floodeval.l3_functions import evaluate_cases,FUNCTIONS
from floodeval.l3_instrument_b34 import Probe,FrameworkPending
from floodeval.b34_types import pack_return,unpack_return

def copy_public_helpers(public,work):
 public=Path(public).resolve();work=Path(work);work.mkdir(parents=True,exist_ok=True)
 for name in ('runner_io_main.py','runner_io_s24.py','runner_io.py'):
  p=public/name
  if name=='runner_io_main.py' and not p.exists():
   # Existing main packets share this public helper (same as MainExecutor).
   p=Path(__file__).resolve().parent.parent/'tasks/_main_shared/runner_io_main.py'
  if p.exists():
   if p.is_symlink() or not p.is_file():raise ValueError('invalid public helper')
   shutil.copyfile(p,work/name)

def evaluate_functions(code,cfg,work,*,timeout=1200,identity=None,windows=None,python=None,public_directory=None):
 if public_directory is not None:
  copy_public_helpers(public_directory,work)
 result={};started=time.monotonic()
 def handler(message,connection):
  if message.get('op')!='ready':raise ValueError('unexpected pure-worker operation')
  if not message.get('function_present'):
   result.update(passed=False,total=0,base_total=0,failed=1,cases=[{'name':'interface','problems':['missing pure function']}]);return {'command':'finish'}
  def remote(*args):
   send_json(connection,{'command':'call','args':args});reply=recv_json(connection)
   if 'raised' in reply:raise RuntimeError(reply['raised']+': '+reply.get('message',''))
   return unpack_return(reply['got'])
  result.update(evaluate_cases(types.SimpleNamespace(**{FUNCTIONS[cfg['contract']]:remote}),cfg['contract']))
  return {'command':'finish'}
 session=run_session(code,cfg,work,handler,kind='functions',timeout=timeout,identity=identity,windows=windows,python=python)
 if not session.get('child_ok'):result.update(passed=False,reason='hidden worker failed')
 result.update(source_sha256=hashlib.sha256(code.encode()).hexdigest(),task_id=cfg['task_id'],elapsed_seconds=time.monotonic()-started,worker_session=session)
 return result

def evaluate_instrument(code,cfg,work,evaluator,*,timeout=1200,identity=None,windows=None,python=None):
 # Probe loads private data in the parent only, lazily after the child asks for it.
 holder={};started=time.monotonic()
 def get_probe():
  if 'probe' not in holder:holder['probe']=Probe(cfg,evaluator)
  return holder['probe']
 def handler(message,connection):
  probe=get_probe();op=message.get('op')
  if op=='mutate':
   changed=probe.mutate(copy.deepcopy(message['value']));probe.replies.append({'actual':message['value'],'injected':changed});return {'value':changed}
  if op=='begin_call':
   def natural():
    send_json(connection,{'command':'natural'})
    while True:
     reply=recv_json(connection)
     if reply.get('op')=='natural_return':return unpack_return(reply['value'])
     if reply.get('op')=='mutate':send_json(connection,handler(reply,connection));continue
     raise ValueError('unexpected natural-return protocol')
   # Preserve Probe.wrap's original validation-before-natural ordering/signature.
   if cfg['contract']=='kittler_main':
    def proxy(counts,edges,rng):return natural()
   elif cfg['contract']=='bmax_otsu':
    def proxy(payload):return natural()
   else:
    def proxy(n,s,s2,k):return natural()
   return {'forced':pack_return(probe.wrap(proxy)(*message['values']))}
  raise ValueError('unexpected instrumentation operation')
 session=run_session(code,cfg,work,handler,kind='instrument',timeout=timeout,identity=identity,windows=windows,python=python)
 checks={};pending=False
 try:
  if session.get('child_ok'):checks=get_probe().validate_outputs(Path(work))
 except Exception as exc:
  pending=True;session['validation_error']=type(exc).__name__+': '+str(exc)
 if not session.get('child_ok'):
  pending=session.get('handler_error_type')!='AssertionError' or not str(session.get('error','')).startswith('AssertionError: B6 ')

 result=dict(passed=bool(checks) and all(checks.values()),checks=checks,source_sha256=hashlib.sha256(code.encode()).hexdigest(),task_id=cfg['task_id'],elapsed_seconds=time.monotonic()-started,worker_session=session,probe_only=True)
 probe=holder.get('probe');trace={'replies':probe.replies,'calls':probe.calls,'matches':probe.matches} if probe else {'replies':[],'calls':[],'matches':[]}
 result['trace']=trace
 if probe is not None:trace['omitted_empty_histograms']=getattr(probe,'omitted_empty_histograms',[])
 if pending:result.update(passed=None,framework_pending=True,status='FRAMEWORK_PENDING')
 result['scoring_policy']='B34'
 return result
