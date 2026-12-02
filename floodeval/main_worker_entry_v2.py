"""Trusted worker-side transport. Contains no expected answers or hidden fixtures.

This standalone file is copied to the worker job and imports no evaluator code.
All numerical comparisons and reference-dependent B6 decisions stay in parent.
"""
import ast,builtins,contextlib,inspect,json,os,socket,struct,sys,time,traceback,urllib.request
from pathlib import Path
from unittest.mock import patch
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
def blocked(*a,**k):raise RuntimeError('B6: GEE/network/file I/O not permitted')
@contextlib.contextmanager
def no_network():
 import ee
 with patch.object(ee,'Initialize',blocked),patch.object(ee.ComputedObject,'getInfo',blocked),patch.object(socket.socket,'connect',blocked),patch.object(socket,'create_connection',blocked),patch.object(urllib.request,'urlopen',blocked):yield
def main(mode):
 token=os.environ.pop('FLOODEVAL_RPC_TOKEN');port=int(os.environ.pop('FLOODEVAL_RPC_PORT'))
 conn=socket.create_connection(('127.0.0.1',port),timeout=30)
 conn.settimeout(max(.1,float(os.environ['FLOODEVAL_DEADLINE'])-time.time()))
 send(conn,{'token':token,'pid':os.getpid()});del token;recv(conn)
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
   send(conn,{'op':'ready','function_present':callable(function)})
   while True:
    command=recv(conn)
    if command.get('command')=='finish':break
    if command.get('command')!='call':raise RuntimeError('invalid pure command')
    try:
     with no_network(),patch.object(builtins,'open',blocked),patch.object(Path,'open',blocked):got=function(*command['args'])
     send(conn,{'got':got})
    except Exception as exc:send(conn,{'raised':type(exc).__name__,'message':str(exc)[:1000]})
  elif mode=='instrument':
   original=ee.ComputedObject.getInfo;depth=0
   def exchange(message):send(conn,message);return recv(conn)
   def observed(self):
    value=original(self)
    return exchange({'op':'mutate','value':value})['value'] if 'Image.reduceRegion' in self.serialize() else value
   def wrap(function):
    def invoke(*args,**kwargs):
     nonlocal depth
     if depth:return function(*args,**kwargs)
     bound=inspect.signature(function).bind(*args,**kwargs);bound.apply_defaults()
     response=exchange({'op':'begin_call','values':list(bound.arguments.values())})
     if response.get('command')!='natural':raise RuntimeError('invalid B6 response')
     depth+=1
     try:natural=function(*args,**kwargs)
     finally:depth-=1
     return exchange({'op':'natural_return','value':natural})['forced']
    return invoke
   tree=ast.parse(source);body=[];found=False
   for node in tree.body:
    body.append(node)
    if isinstance(node,ast.FunctionDef) and node.name==name:
     found=True;body.extend(ast.parse(name+' = _private_b6_wrap('+name+')').body)
   if not found:raise ValueError('required pure function missing')
   tree.body=body;ast.fix_missing_locations(tree);ee.ComputedObject.getInfo=observed
   try:
    try:exec(compile(tree,'candidate.py','exec'),{'__name__':'__main__','__file__':'candidate.py','_private_b6_wrap':wrap})
    except SystemExit as exc:
     if not (exc.code is None or isinstance(exc.code,int) and exc.code==0):raise
   finally:ee.ComputedObject.getInfo=original
  else:raise ValueError('unknown mode')
  send(conn,{'op':'done'});recv(conn)
 except BaseException as exc:
  send(conn,{'op':'error','type':type(exc).__name__});traceback.print_exc();raise
 finally:conn.close()
if __name__=='__main__':main(sys.argv[1])
