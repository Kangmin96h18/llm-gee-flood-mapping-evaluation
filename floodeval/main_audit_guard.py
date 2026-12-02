"""B21 accidental-access guard, NOT an adversarial Python/native-code sandbox.

Standalone and safe to copy to public work. Contains no evaluator paths/answers.
Runtime roots are read-only. Only the fresh work directory permits writes.
"""
import ctypes,json,os,sys,threading,time

def install(work):
 work=os.path.normcase(os.path.realpath(os.fspath(work)))
 runtime=tuple(set(os.path.normcase(os.path.realpath(p)) for p in (sys.prefix,sys.base_prefix,sys.exec_prefix,sys.base_exec_prefix)))
 log=os.open(os.path.join(work,'audit_events.jsonl'),os.O_CREAT|os.O_APPEND|os.O_WRONLY,0o600)
 local=threading.local()
 def under(p,r):return p==r or p.startswith(r+os.sep)
 def resolve(value):
  if value is None:value='.'
  if isinstance(value,int):return None
  value=os.fsdecode(value)
  return os.path.normcase(os.path.realpath(os.path.abspath(value)))
 def allowed_path(value,write=False):
  p=resolve(value)
  if p is None:return False,p
  # Prevent NTFS alternate streams. A drive colon at index 1 is normal.
  if ':' in p[2:]:return False,p
  return under(p,work) or (not write and any(under(p,r) for r in runtime)),p
 def record(event,paths,allowed,reason):
  os.write(log,(json.dumps({'time':time.time(),'event':event,'paths':paths,'allowed':allowed,'reason':reason},ensure_ascii=False)+'\n').encode('utf-8'))
 def hook(event,args):
  if getattr(local,'busy',False):return
  local.busy=True
  try:
   specs=[];reason='path_policy';deny=False
   if event=='open':
    value,mode,flags=args;write=bool((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)) or (isinstance(mode,str) and any(x in mode for x in 'wax+'))
    specs=[(value,write)]
   elif event in {'os.listdir','os.scandir','os.chdir'}:specs=[(args[0] if args else '.',False)]
   elif event in {'os.remove','os.rmdir','os.mkdir','os.chmod','os.chown','os.utime','os.truncate'}:specs=[(args[0],True)]
   elif event in {'os.rename','os.replace'}:specs=[(args[0],True),(args[1],True)]
   elif event in {'os.link','os.symlink'}:deny=True;reason='link_creation_forbidden'
   elif event=='subprocess.Popen' or event in {'os.system','os.posix_spawn','os.fork','os.forkpty','os.startfile'} or event.startswith(('os.exec','os.spawn')):deny=True;reason='external_process_forbidden'
   elif event=='ctypes.dlopen':
    value=args[0]
    if not isinstance(value,(str,bytes)) or not os.path.isabs(value):deny=True;reason='unresolved_native_library_after_bootstrap'
    else:specs=[(value,False)];reason='native_library_runtime_roots_only'
   else:return
   checked=[allowed_path(value,write) for value,write in specs];allowed=not deny and all(ok for ok,p in checked)
   record(event,[p for ok,p in checked],allowed,reason)
   if not allowed:raise PermissionError('B21 audit blocked '+event+' ('+reason+')')
  finally:local.busy=False
 sys.addaudithook(hook)
 record('guard_installed',[work,*runtime],True,'work_read_write_runtime_read_only_nonadversarial')
 # rasterio opens data in native code, which does not emit CPython open events.
 # Guard its public file entry as well; this is still not a native-code sandbox.
 if 'rasterio' in sys.modules:
  rio=sys.modules['rasterio'];original=rio.open
  def checked_open(path,*args,**kwargs):
   mode=kwargs.get('mode',args[0] if args else 'r');ok,p=allowed_path(path,mode!='r')
   record('rasterio.open',[p],ok,'native_file_entry')
   if not ok:raise PermissionError('B21 audit blocked rasterio.open')
   return original(path,*args,**kwargs)
  rio.open=checked_open
 return {'work':work,'runtime':runtime,'security_boundary':False}
