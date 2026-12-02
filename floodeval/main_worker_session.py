"""Bounded authenticated JSON channel; never unpickle worker-controlled data."""
import subprocess,traceback
import concurrent.futures,hashlib,json,os,secrets,shutil,socket,struct,sys,time
from pathlib import Path
from floodeval.main_simple_dispatch import dispatch,config_from_env,audit_summary
from floodeval.main_identity import child_env
from floodeval.main_path_check_v2 import scan_source
MAX_FRAME=64*1024*1024
def send_json(connection,value):
 if isinstance(connection,TraceConnection):value=connection.outbound(value)
 raw=json.dumps(value,allow_nan=False,separators=(',',':')).encode('utf-8')
 if len(raw)>MAX_FRAME:raise ValueError('worker JSON frame too large')
 connection.sendall(struct.pack('!I',len(raw))+raw)
def recv_json(connection):
 def take(n):
  out=bytearray()
  while len(out)<n:
   b=connection.recv(min(n-len(out),1048576))
   if not b:raise EOFError('worker closed JSON channel')
   out.extend(b)
  return out
 size=struct.unpack('!I',take(4))[0]
 if size>MAX_FRAME:raise ValueError('worker JSON frame too large')
 value=json.loads(take(size).decode('utf-8'))
 return connection.inbound(value) if isinstance(connection,TraceConnection) else value


class TraceConnection:
 """Parent-only trace, after authentication; tokens never enter this file."""
 def __init__(self,connection,path):
  self.connection=connection;self.path=Path(path);self.last_request=None;self.sequence=0;self.last_seen=0
  self.fd=os.open(self.path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
 def emit(self,direction,value):
  raw=(json.dumps({'time':time.time(),'direction':direction,'payload':value},allow_nan=False)+'\n').encode('utf-8')
  while raw:raw=raw[os.write(self.fd,raw):]
 def inbound(self,value):
  self.emit('request',value)
  request=value.get('request_id')
  if not isinstance(request,int) or request<=self.last_seen:raise ValueError('invalid RPC request ID')
  if not isinstance(value.get('thread_id'),int):raise ValueError('missing RPC thread association')
  self.last_seen=request;self.last_request=request;return value
 def outbound(self,value):
  self.sequence+=1;value=dict(value,reply_to=self.last_request,response_id=self.sequence)
  self.emit('reply',value);return value
 def __getattr__(self,name):return getattr(self.connection,name)
 def close(self):
  os.close(self.fd);self.connection.close()

def run_session(code,cfg,work,handler,*,kind,timeout,identity=None,windows=None,python=None):
 from floodeval.main_identity import config_from_env as identity_config
 windows=windows or config_from_env();identity=identity if identity is not None else identity_config()
 work=Path(work);work.mkdir(parents=True,exist_ok=True)
 review=scan_source(code,work)
 (work/'static_path_review.json').write_text(json.dumps(review,indent=2),encoding='utf-8')
 if not review['passed']:return {'child_ok':False,'reason':'static_path_review_failed','review':review}
 (work/'candidate.py').write_text(code,encoding='utf-8',newline='');(work/'task.json').write_text(json.dumps(cfg),encoding='utf-8')
 if windows.get('mode')=='worker':raise ValueError('B21 forbids obsolete worker mode')
 actual=work
 source_root=Path(__file__).resolve().parent
 for source,name in [(Path(__file__).with_name('main_worker_entry_b34.py'),'_worker_entry.py'),(source_root/'main_identity.py','_identity_worker.py'),(source_root/'main_audit_guard.py','_audit_guard.py'),(source_root/'b34_types.py','_b34_types.py')]:shutil.copyfile(source,actual/name)
 # The worker receives no evaluator paths, expected values, fixtures file or key value.
 listener=socket.socket();listener.bind(('127.0.0.1',0));listener.listen(1);listener.settimeout(.5)
 token=secrets.token_hex(32);env=child_env(identity);env.update(FLOODEVAL_RPC_PORT=str(listener.getsockname()[1]),FLOODEVAL_RPC_TOKEN=token,FLOODEVAL_DEADLINE=str(time.time()+timeout))
 started=time.monotonic();connection=None;result={};error=None;stage="accept"
 pool=concurrent.futures.ThreadPoolExecutor(max_workers=1)
 future=pool.submit(dispatch,[python or sys.executable,'-B','-s','-X','utf8',str(actual/'_worker_entry.py'),kind],cwd=actual,env=env,timeout=timeout,kind=kind,config=windows)
 try:
  while connection is None:
   if future.done():raise RuntimeError('worker exited before authenticated handshake')
   if time.monotonic()-started>min(30,timeout):raise TimeoutError('worker handshake deadline')
   try:connection,_=listener.accept()
   except socket.timeout:continue
  connection.settimeout(max(.001,timeout-(time.monotonic()-started)))
  stage="loopback_handshake";handshake=recv_json(connection)
  if not isinstance(handshake,dict) or not secrets.compare_digest(str(handshake.get('token','')),token):raise RuntimeError('worker authentication failed')
  result['worker_pid']=handshake.get('pid');send_json(connection,{'accepted':True})
  trace_path=work.parent/(work.name+'_rpc_trace.jsonl')
  connection=TraceConnection(connection,trace_path);result['rpc_trace']=str(trace_path)
  while True:
   stage="loopback_receive";message=recv_json(connection)
   if message.get('op')=='done':result['done']=message;send_json(connection,{'ok':True});break
   if message.get('op')=='error':raise RuntimeError('worker error: '+str(message.get('type','unknown')))
   stage="trusted_handler_or_nested_loopback";reply=handler(message,connection)
   stage="loopback_send";send_json(connection,reply)
 except Exception as exc:
  error=type(exc).__name__+': '+str(exc)
  result['handler_error_type']=type(exc).__name__
  result['failure_stage']=stage;result['error_traceback']=traceback.format_exc();result['rpc_peer']='127.0.0.1'
  result['elapsed_at_error_seconds']=time.monotonic()-started;result['configured_timeout_seconds']=timeout
  if connection:
   try:send_json(connection,{'error':'trusted worker session terminated'})
   except Exception:pass
 finally:
  if connection:connection.close()
  listener.close()
  try:
   proc=future.result(timeout=max(1,timeout-(time.monotonic()-started))+15)
   out=proc.stdout.decode('utf-8','replace');err=proc.stderr.decode('utf-8','replace')
   (work/'stdout.log').write_text(out,encoding='utf-8');(work/'stderr.log').write_text(err,encoding='utf-8')
   result['execution']={'returncode':proc.returncode,'elapsed_seconds':time.monotonic()-started};result['child_ok']=proc.returncode==0 and error is None
  except Exception as exc:
   result.update(child_ok=False,error='worker execution: '+type(exc).__name__,dispatch_error_type=type(exc).__name__,dispatch_timed_out=isinstance(exc,subprocess.TimeoutExpired))
   for name,value in [('stdout.log',getattr(exc,'stdout',None)),('stderr.log',getattr(exc,'stderr',None))]:
    (work/name).write_text(value.decode('utf-8','replace') if isinstance(value,bytes) else str(value or ''),encoding='utf-8')
  pool.shutdown(wait=True)
 if error:result['error']=error
 result['execution_route']='B21_simple_current_user_audit'
 result['audit_log']=str(work/'audit_events.jsonl')
 result['audit_review']=audit_summary(work)
 if not result['audit_review']['passed']:result['child_ok']=False;result.setdefault('error','runtime_audit_failed')
 return result
