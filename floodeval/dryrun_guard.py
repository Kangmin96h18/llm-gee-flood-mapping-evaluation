"""Night DRY RUN guard: no provider construction/traffic, no .env reads.

Standalone network half is copied to controlled child workspaces. This is a
test guard, not an adversarial/native-code security boundary.
"""
import contextlib,http.client,ipaddress,json,os,socket,sys,threading,time,urllib.parse,urllib.request
from pathlib import Path
from unittest.mock import patch
ALLOWED={'earthengine.googleapis.com','earthengine-highvolume.googleapis.com','oauth2.googleapis.com','accounts.google.com','storage.googleapis.com','www.googleapis.com','localhost','127.0.0.1','::1'}
def install_network_guard(log_path):
 log_path=Path(log_path);log_path.parent.mkdir(parents=True,exist_ok=True)
 fd=os.open(str(log_path),os.O_CREAT|os.O_WRONLY|os.O_APPEND,0o600);lock=threading.Lock();ips={'127.0.0.1','::1'}
 def record(event,host,allowed):
  with lock:os.write(fd,(json.dumps({'time':time.time(),'event':event,'host':host,'allowed':allowed})+'\n').encode())
 def check(host,event):
  if isinstance(host,bytes):host=host.decode('ascii')
  host=str(host).lower().rstrip('.')
  allowed=host in ALLOWED or host.endswith('.googleusercontent.com')
  record(event,host,allowed)
  if not allowed:raise PermissionError('DRY RUN denies non-GEE network destination')
 def url(value,event):
  value=getattr(value,'full_url',value);check(urllib.parse.urlsplit(str(value)).hostname,event)
 original_urlopen=urllib.request.urlopen
 def guarded_urlopen(value,*a,**kw):url(value,'urllib');return original_urlopen(value,*a,**kw)
 urllib.request.urlopen=guarded_urlopen
 original_http=http.client.HTTPConnection.connect
 def guarded_http(self,*a,**kw):check(self.host,'http.connect');return original_http(self,*a,**kw)
 http.client.HTTPConnection.connect=guarded_http
 original_dns=socket.getaddrinfo
 def guarded_dns(host,*a,**kw):
  check(host,'dns');rows=original_dns(host,*a,**kw)
  for row in rows:ips.add(row[4][0])
  return rows
 socket.getaddrinfo=guarded_dns
 original_connect=socket.socket.connect
 def guarded_connect(self,address):
  if isinstance(address,tuple):
   host=str(address[0]);allowed=host in ips or host in {'localhost'}
   record('socket.connect',host,allowed)
   if not allowed:raise PermissionError('DRY RUN denies unregistered socket destination')
  return original_connect(self,address)
 socket.socket.connect=guarded_connect
 import requests,httplib2
 original_request=requests.sessions.Session.request
 def guarded_request(self,method,value,*a,**kw):url(value,'requests');return original_request(self,method,value,*a,**kw)
 requests.sessions.Session.request=guarded_request
 original_httplib=httplib2.Http.request
 def guarded_httplib(self,uri,*a,**kw):url(uri,'httplib2');return original_httplib(self,uri,*a,**kw)
 httplib2.Http.request=guarded_httplib
 def audit(event,args):
  if event=='open' and args and isinstance(args[0],(str,bytes,os.PathLike)):
   if os.path.basename(os.fsdecode(args[0])).lower()=='.env':
    record('dotenv_blocked','.env',False);raise PermissionError('DRY RUN refuses .env access')
 sys.addaudithook(audit);record('guard_installed','GEE_ONLY',True)

class ProviderConstructionGuard:
 def __init__(self):self.attempts=0;self.stack=contextlib.ExitStack()
 def __enter__(self):
  from floodeval.main_client import OpenRouterToolsClient
  from floodeval.llm import LLMClient
  def blocked(*a,**kw):self.attempts+=1;raise PermissionError('DRY RUN forbids real model client construction')
  self.stack.enter_context(patch.object(OpenRouterToolsClient,'__init__',blocked))
  self.stack.enter_context(patch.object(LLMClient,'__init__',blocked));return self
 def __exit__(self,*args):return self.stack.__exit__(*args)

@contextlib.contextmanager
def instrument_child_bootstraps():
 """Inject network-only guards into COPIES of trusted identity modules."""
 import shutil
 original=shutil.copyfile;identity=Path(__file__).with_name('main_identity.py').resolve();guard=Path(__file__).resolve()
 def copyfile(source,target,*a,**kw):
  result=original(source,target,*a,**kw)
  if Path(source).resolve()==identity and Path(target).name=='_identity_worker.py':
   destination=Path(target);original(guard,destination.parent/'_offline_network_guard.py')
   text=destination.read_text(encoding='utf-8');needle='from __future__ import annotations\n';assert text.count(needle)==1
   text=text.replace(needle,needle+"from _offline_network_guard import install_network_guard\ninstall_network_guard('provider_network.jsonl')\n")
   destination.write_text(text,encoding='utf-8',newline='')
  return result
 with patch.object(shutil,'copyfile',copyfile):yield
