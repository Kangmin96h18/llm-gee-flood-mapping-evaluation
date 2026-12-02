"""One OS-identity dispatcher for normal/functions/instrument/probe workers.

Formal execution fails closed. This module never creates users, changes ACLs,
installs software or writes passwords. Native logon is not used by unit tests.
"""
from __future__ import annotations
import ctypes as C
from ctypes import wintypes as W
import os,subprocess,time,uuid,shutil,json
from pathlib import Path
KINDS={'normal','functions','instrument','probe'}

def config_from_env(environ=None):
 env=os.environ if environ is None else environ;phase=env.get('FLOODEVAL_EXECUTION_PHASE','offline')
 if phase not in ('offline','calibration','formal'):raise ValueError('unknown execution phase')
 mode=env.get('FLOODEVAL_WINDOWS_MODE','worker' if phase=='formal' else 'current')
 cfg={'phase':phase,'mode':mode,'isolation_not_active':mode!='worker'}
 if phase=='formal' and mode!='worker':raise RuntimeError('formal mode requires Windows worker; no current-user fallback')
 if mode=='worker':
  cfg.update(username=env.get('FLOODEVAL_WINDOWS_USER'),domain='.',credential_target=env.get('FLOODEVAL_WINDOWS_CREDENTIAL_TARGET'),python=env.get('FLOODEVAL_WORKER_PYTHON'),workspace_root=env.get('FLOODEVAL_WORKER_ROOT',r'E:\Final_model_worker'))
  if not all(cfg.get(k) for k in ('username','credential_target','python')):raise RuntimeError('Windows worker configuration missing; no fallback')
 elif mode!='current':raise ValueError('unknown Windows execution mode')
 return cfg

def clean_env(env,cwd,worker=False):
 names={'SYSTEMROOT','WINDIR','SYSTEMDRIVE','COMSPEC','PATHEXT','PATH','TEMP','TMP','LANG','LC_ALL','PROJ_LIB','PROJ_DATA','GDAL_DATA','FLOODEVAL_DEADLINE','FLOODEVAL_IDENTITY_CONFIG','PYTHONIOENCODING','PYTHONDONTWRITEBYTECODE','FLOODEVAL_RPC_PORT','FLOODEVAL_RPC_TOKEN'}
 if not worker:names|={'USERPROFILE','APPDATA','LOCALAPPDATA'}
 result={k:str(v) for k,v in env.items() if k in names}
 if worker:
  result['TEMP']=result['TMP']=str(cwd)
  result.pop('PROJ_LIB',None);result.pop('PROJ_DATA',None);result.pop('GDAL_DATA',None)
 return result

def dispatch(argv,*,cwd,env,timeout,kind,config=None,worker_backend=None):
 if kind not in KINDS:raise ValueError('unknown worker kind')
 cfg=config if config is not None else config_from_env()
 if cfg.get('phase')=='formal' and cfg.get('mode')!='worker':raise RuntimeError('formal mode requires worker; no fallback')
 if timeout<=0:raise TimeoutError('worker deadline exhausted')
 filtered=clean_env(env,cwd,cfg['mode']=='worker')
 if cfg['mode']=='current':return subprocess.run(argv,cwd=cwd,env=filtered,capture_output=True,timeout=timeout,stdin=subprocess.DEVNULL)
 try:return (worker_backend or native_run)(argv,cwd=Path(cwd),env=filtered,timeout=timeout,kind=kind,config=cfg)
 except subprocess.TimeoutExpired as exc:raise subprocess.TimeoutExpired('Windows worker',timeout,output=exc.output,stderr=exc.stderr) from None
 except Exception as exc:
  # Credential/backend exception text may contain a secret. Never forward it.
  raise RuntimeError('Windows worker launch/execution failed; no fallback; type='+type(exc).__name__) from None

def stage_job(work,config):
 root=Path(config['workspace_root']).resolve()
 if not root.is_dir():raise RuntimeError('worker root not provisioned; run user acceptance first')
 job=root/('job_'+uuid.uuid4().hex);job.mkdir()
 public_names={'solution.py','candidate.py','probe.py','input.json','task.json','runner_io_main.py','runner_io_s24.py','runner_io.py'}
 for p in Path(work).iterdir():
  if p.is_file() and p.name in public_names:
   if p.is_symlink() or not p.resolve().is_relative_to(Path(work).resolve()):raise RuntimeError('public input resolves outside its work directory')
   shutil.copyfile(p,job/p.name)
 return job

def collect_outputs(job,work):
 job=Path(job).resolve();work=Path(work)
 candidates=[job/'result.json']+list((job/'outputs').glob('*')) if (job/'outputs').exists() else [job/'result.json']
 for p in candidates:
  if not p.exists():continue
  if not p.is_file() or p.is_symlink() or not p.resolve().is_relative_to(job):raise RuntimeError('worker output escapes its job')
  relative=p.relative_to(job);dest=work/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)

def native_run(argv,*,cwd,env,timeout,kind,config):
 """CreateProcessWithLogonW + credential manager + kill-on-close job object.

Passwords live only in mutable native memory, zeroed before CredFree. stdout/
stderr are redirected by a trusted Python trampoline; no handle inheritance is
needed across user tokens. Neither credentials nor environment are logged.
"""
 if os.name!='nt':raise RuntimeError('Windows required')
 adv=C.WinDLL('advapi32',use_last_error=True);kernel=C.WinDLL('kernel32',use_last_error=True)
 class CREDENTIAL(C.Structure):
  _fields_=[('Flags',W.DWORD),('Type',W.DWORD),('TargetName',W.LPWSTR),('Comment',W.LPWSTR),('LastWritten',W.FILETIME),('CredentialBlobSize',W.DWORD),('CredentialBlob',C.POINTER(W.BYTE)),('Persist',W.DWORD),('AttributeCount',W.DWORD),('Attributes',C.c_void_p),('TargetAlias',W.LPWSTR),('UserName',W.LPWSTR)]
 class STARTUP(C.Structure):
  _fields_=[('cb',W.DWORD),('lpReserved',W.LPWSTR),('lpDesktop',W.LPWSTR),('lpTitle',W.LPWSTR),('dwX',W.DWORD),('dwY',W.DWORD),('dwXSize',W.DWORD),('dwYSize',W.DWORD),('dwXCountChars',W.DWORD),('dwYCountChars',W.DWORD),('dwFillAttribute',W.DWORD),('dwFlags',W.DWORD),('wShowWindow',W.WORD),('cbReserved2',W.WORD),('lpReserved2',C.POINTER(W.BYTE)),('hStdInput',W.HANDLE),('hStdOutput',W.HANDLE),('hStdError',W.HANDLE)]
 class PROCESS(C.Structure):_fields_=[('hProcess',W.HANDLE),('hThread',W.HANDLE),('dwProcessId',W.DWORD),('dwThreadId',W.DWORD)]
 class BASIC_LIMIT(C.Structure):
  _fields_=[('PerProcessUserTimeLimit',C.c_longlong),('PerJobUserTimeLimit',C.c_longlong),('LimitFlags',W.DWORD),('MinimumWorkingSetSize',C.c_size_t),('MaximumWorkingSetSize',C.c_size_t),('ActiveProcessLimit',W.DWORD),('Affinity',C.c_size_t),('PriorityClass',W.DWORD),('SchedulingClass',W.DWORD)]
 class IO_COUNTERS(C.Structure):_fields_=[(x,C.c_ulonglong) for x in ('ReadOperationCount','WriteOperationCount','OtherOperationCount','ReadTransferCount','WriteTransferCount','OtherTransferCount')]
 class EXTENDED_LIMIT(C.Structure):_fields_=[('BasicLimitInformation',BASIC_LIMIT),('IoInfo',IO_COUNTERS),('ProcessMemoryLimit',C.c_size_t),('JobMemoryLimit',C.c_size_t),('PeakProcessMemoryUsed',C.c_size_t),('PeakJobMemoryUsed',C.c_size_t)]
 adv.CredReadW.argtypes=[W.LPCWSTR,W.DWORD,W.DWORD,C.POINTER(C.POINTER(CREDENTIAL))];adv.CredReadW.restype=W.BOOL
 adv.CredFree.argtypes=[C.c_void_p]
 adv.CreateProcessWithLogonW.argtypes=[W.LPCWSTR,W.LPCWSTR,W.LPCWSTR,W.DWORD,W.LPCWSTR,W.LPWSTR,W.DWORD,C.c_void_p,W.LPCWSTR,C.POINTER(STARTUP),C.POINTER(PROCESS)];adv.CreateProcessWithLogonW.restype=W.BOOL
 kernel.CreateJobObjectW.argtypes=[C.c_void_p,W.LPCWSTR];kernel.CreateJobObjectW.restype=W.HANDLE
 kernel.SetInformationJobObject.argtypes=[W.HANDLE,C.c_int,C.c_void_p,W.DWORD];kernel.SetInformationJobObject.restype=W.BOOL
 kernel.AssignProcessToJobObject.argtypes=[W.HANDLE,W.HANDLE];kernel.AssignProcessToJobObject.restype=W.BOOL
 kernel.ResumeThread.argtypes=[W.HANDLE];kernel.ResumeThread.restype=W.DWORD
 kernel.WaitForSingleObject.argtypes=[W.HANDLE,W.DWORD];kernel.WaitForSingleObject.restype=W.DWORD
 kernel.GetExitCodeProcess.argtypes=[W.HANDLE,C.POINTER(W.DWORD)];kernel.GetExitCodeProcess.restype=W.BOOL
 kernel.TerminateProcess.argtypes=[W.HANDLE,W.UINT];kernel.TerminateJobObject.argtypes=[W.HANDLE,W.UINT]
 kernel.CloseHandle.argtypes=[W.HANDLE]
 def check(ok,operation):
  if not ok:raise OSError(C.get_last_error(),operation)
 cred=C.POINTER(CREDENTIAL)();password=None;job=None;pi=PROCESS();started=time.monotonic()
 try:
  check(adv.CredReadW(config['credential_target'],1,0,C.byref(cred)),'CredReadW')
  user=cred.contents.UserName or ''
  if user.casefold().split('\\')[-1]!=config['username'].casefold():raise RuntimeError('credential username mismatch')
  size=cred.contents.CredentialBlobSize
  if not size or size%2:raise RuntimeError('credential blob is not UTF-16 password')
  password=C.create_unicode_buffer(size//2+1);C.memmove(password,cred.contents.CredentialBlob,size)
  executable=str(Path(config['python']).resolve())
  if not Path(executable).is_file():raise RuntimeError('worker Python does not exist')
  # Arguments supplied by our adapter always name a trusted script, not a shell.
  if len(argv)<2:raise ValueError('script command required')
  script_index=next((i for i in range(1,len(argv)) if str(argv[i]).endswith('.py')),None)
  if script_index is None:raise ValueError('Python script command required')
  script=str(argv[script_index]);script_args=list(map(str,argv[script_index+1:]))
  stdout=cwd/'_worker_stdout.log';stderr=cwd/'_worker_stderr.log'
  trampoline="import sys,runpy;sys.stdout=open('_worker_stdout.log','w',encoding='utf-8',buffering=1);sys.stderr=open('_worker_stderr.log','w',encoding='utf-8',buffering=1);sys.argv="+repr([script,*script_args])+";runpy.run_path("+repr(script)+",run_name='__main__')"
  command=C.create_unicode_buffer(subprocess.list2cmdline([executable,'-B','-s','-X','utf8','-c',trampoline]))
  env=dict(env);env['PATH']=str(Path(executable).parent)+';'+os.path.join(os.environ['SYSTEMROOT'],'System32')
  block=C.create_unicode_buffer('\0'.join(k+'='+v for k,v in sorted(env.items()))+'\0')
  si=STARTUP();si.cb=C.sizeof(si);si.dwFlags=1;si.wShowWindow=0
  # LOGON_WITH_PROFILE (not NETCREDENTIALS_ONLY), SUSPENDED, UNICODE, NO_WINDOW.
  check(adv.CreateProcessWithLogonW(config['username'],config.get('domain','.'),password,1,executable,command,0x4|0x400|0x08000000,block,str(cwd),C.byref(si),C.byref(pi)),'CreateProcessWithLogonW')
  C.memset(password,0,C.sizeof(password))
  job=kernel.CreateJobObjectW(None,None);check(job,'CreateJobObjectW')
  limits=EXTENDED_LIMIT();limits.BasicLimitInformation.LimitFlags=0x2000
  check(kernel.SetInformationJobObject(job,9,C.byref(limits),C.sizeof(limits)),'SetInformationJobObject')
  check(kernel.AssignProcessToJobObject(job,pi.hProcess),'AssignProcessToJobObject')
  if kernel.ResumeThread(pi.hThread)==0xffffffff:check(False,'ResumeThread')
  remaining=max(0,timeout-(time.monotonic()-started));wait=kernel.WaitForSingleObject(pi.hProcess,min(int(remaining*1000),0xfffffffe))
  if wait==258:
   kernel.TerminateJobObject(job,124);kernel.WaitForSingleObject(pi.hProcess,10000)
   raise subprocess.TimeoutExpired(argv,timeout,output=stdout.read_bytes() if stdout.exists() else b'',stderr=stderr.read_bytes() if stderr.exists() else b'')
  check(wait==0,'WaitForSingleObject');exitcode=W.DWORD();check(kernel.GetExitCodeProcess(pi.hProcess,C.byref(exitcode)),'GetExitCodeProcess')
  return subprocess.CompletedProcess(argv,exitcode.value,stdout.read_bytes() if stdout.exists() else b'',stderr.read_bytes() if stderr.exists() else b'')
 finally:
  if password is not None:C.memset(password,0,C.sizeof(password))
  if cred:
   if cred.contents.CredentialBlob and cred.contents.CredentialBlobSize:C.memset(cred.contents.CredentialBlob,0,cred.contents.CredentialBlobSize)
   adv.CredFree(cred)
  if pi.hProcess:
   # Also kills a suspended child when setup fails, never leaves it behind.
   kernel.TerminateProcess(pi.hProcess,125);kernel.CloseHandle(pi.hProcess)
  if pi.hThread:kernel.CloseHandle(pi.hThread)
  if job:kernel.CloseHandle(job)
