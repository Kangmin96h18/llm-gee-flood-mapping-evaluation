"""Trusted B34 worker: JSON only, typed returns and serialized RPC transactions."""
import ast,builtins,contextlib,inspect,json,os,socket,struct,sys,threading,time,traceback,urllib.request
from pathlib import Path
from unittest.mock import patch
try:
 from floodeval.b34_types import pack_return,unpack_return,cd_mapping,restore_return
except ModuleNotFoundError:
 from _b34_types import pack_return,unpack_return,cd_mapping,restore_return
MAX_FRAME=64*1024*1024

def send(connection,value):
 raw=json.dumps(value,allow_nan=False,separators=(',',':')).encode()
 if len(raw)>MAX_FRAME:raise ValueError('frame size')
 connection.sendall(struct.pack('!I',len(raw))+raw)

def recv(connection):
 def take(n):
  out=bytearray()
  while len(out)<n:
   part=connection.recv(min(n-len(out),1048576))
   if not part:raise EOFError('parent closed')
   out.extend(part)
  return out
 n=struct.unpack('!I',take(4))[0]
 if n>MAX_FRAME:raise ValueError('frame size')
 reply=json.loads(take(n).decode())
 if 'error' in reply:raise RuntimeError('parent rejected operation')
 return reply

class Channel:
 def __init__(self,connection):self.connection=connection;self.lock=threading.RLock();self.sequence=0
 def exchange(self,message):
  with self.lock:
   self.sequence+=1;request_id=self.sequence
   send(self.connection,dict(message,request_id=request_id,thread_id=threading.get_ident()))
   reply=recv(self.connection)
   if reply.get('reply_to')!=request_id:raise RuntimeError('B34 RPC reply ID mismatch')
   return reply

def blocked(*a,**k):raise RuntimeError('B6: GEE/network/file I/O not permitted')
@contextlib.contextmanager
def no_network():
 import ee
 with patch.object(ee,'Initialize',blocked),patch.object(ee.ComputedObject,'getInfo',blocked),patch.object(socket.socket,'connect',blocked),patch.object(socket,'create_connection',blocked),patch.object(urllib.request,'urlopen',blocked):yield

def execute_tree(tree,namespace):
 try:exec(compile(tree,'candidate.py','exec'),namespace)
 except SystemExit as exc:
  if not (exc.code is None or isinstance(exc.code,int) and exc.code==0):raise

def main(mode):
 token=os.environ.pop('FLOODEVAL_RPC_TOKEN');port=int(os.environ.pop('FLOODEVAL_RPC_PORT'))
 conn=socket.create_connection(('127.0.0.1',port),timeout=30)
 conn.settimeout(max(.1,float(os.environ['FLOODEVAL_DEADLINE'])-time.time()))
 send(conn,{'token':token,'pid':os.getpid()});del token;recv(conn);channel=Channel(conn)
 import ee,numpy,rasterio
 from _identity_worker import install_ee_identity
 install_ee_identity(ee,json.loads(os.environ.pop('FLOODEVAL_IDENTITY_CONFIG')))
 cfg=json.loads(Path('task.json').read_text(encoding='utf-8'));source=Path('candidate.py').read_text(encoding='utf-8')
 from _audit_guard import install
 install(Path.cwd())
 name={'kittler_main':'kittler_split','bmax_otsu':'bmax_otsu','change_detection':'cd_threshold'}[cfg['contract']]
 try:
  if mode=='functions':
   namespace={'__name__':'b6_candidate_import','__file__':'candidate.py'}
   with no_network():exec(compile(source,'candidate.py','exec'),namespace)
   function=namespace.get(name)
   command=channel.exchange({'op':'ready','function_present':callable(function)})
   while command.get('command')!='finish':
    if command.get('command')!='call':raise RuntimeError('invalid pure command')
    try:
     with no_network(),patch.object(builtins,'open',blocked),patch.object(Path,'open',blocked):got=function(*command['args'])
     message={'op':'function_return','got':pack_return(got)}
    except Exception as exc:message={'op':'function_return','raised':type(exc).__name__,'message':str(exc)[:1000]}
    command=channel.exchange(message)
  elif mode=='instrument':
   original=ee.ComputedObject.getInfo;depth=0
   def observed(self):
    value=original(self)
    return channel.exchange({'op':'mutate','value':value})['value'] if 'Image.reduceRegion' in self.serialize() else value
   def wrap(function):
    def invoke(*args,**kwargs):
     with channel.lock:
      nonlocal depth
      if depth:return function(*args,**kwargs)
      bound=inspect.signature(function).bind(*args,**kwargs);bound.apply_defaults()
      response=channel.exchange({'op':'begin_call','values':list(bound.arguments.values())})
      if response.get('command')!='natural':raise RuntimeError('invalid B6 response')
      depth+=1
      try:natural=function(*args,**kwargs)
      finally:depth-=1
      forced=unpack_return(channel.exchange({'op':'natural_return','value':pack_return(natural)})['forced'])
      if cfg['contract']=='change_detection':return restore_return(natural,cd_mapping(forced))
      return forced
    return invoke
   tree=ast.parse(source);body=[];found=False
   for node in tree.body:
    body.append(node)
    if isinstance(node,ast.FunctionDef) and node.name==name:
     found=True;body.extend(ast.parse(name+' = _private_b6_wrap('+name+')').body)
   if not found:raise ValueError('required pure function missing')
   tree.body=body;ast.fix_missing_locations(tree);ee.ComputedObject.getInfo=observed
   try:execute_tree(tree,{'__name__':'__main__','__file__':'candidate.py','_private_b6_wrap':wrap})
   finally:ee.ComputedObject.getInfo=original
  else:raise ValueError('unknown mode')
  channel.exchange({'op':'done'})
 except BaseException as exc:
  try:channel.exchange({'op':'error','type':type(exc).__name__})
  except Exception:pass
  traceback.print_exc();raise
 finally:conn.close()
if __name__=='__main__':main(sys.argv[1])
