"""B21 current-user launcher. No account, credential-manager or ACL operations."""
import json,os,subprocess
from pathlib import Path
KINDS={'normal','functions','instrument','probe'}
# B22: explicit names only; unknown secrets and custom prefixes never propagate.
ENV_ALLOW={'SYSTEMROOT','WINDIR','PATH','PATHEXT','COMSPEC','NUMBER_OF_PROCESSORS','OS',
 'PROCESSOR_ARCHITECTURE','PROCESSOR_ARCHITEW6432','PROCESSOR_IDENTIFIER','PROCESSOR_LEVEL','PROCESSOR_REVISION',
 'TEMP','TMP','TMPDIR','LANG','LC_ALL','PROJ_LIB','PROJ_DATA','GDAL_DATA',
 'PYTHONIOENCODING','PYTHONDONTWRITEBYTECODE','PYTHONNOUSERSITE',
 'FLOODEVAL_IDENTITY_CONFIG','FLOODEVAL_RPC_PORT','FLOODEVAL_RPC_TOKEN','FLOODEVAL_DEADLINE','FLOODEVAL_EXECUTION_PHASE'}
def audit_summary(work):
 p=Path(work)/'audit_events.jsonl'
 try:
  rows=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
  installed=bool(rows) and rows[0].get('event')=='guard_installed'
  denied=sum(r.get('allowed') is False for r in rows)
  return {'passed':installed and denied==0,'installed':installed,'denied':denied,'events':len(rows),'path':str(p)}
 except (OSError,ValueError):return {'passed':False,'installed':False,'reason':'audit evidence missing or invalid','path':str(p)}
def config_from_env(environ=None):
 env=os.environ if environ is None else environ
 return {'mode':'current','phase':env.get('FLOODEVAL_EXECUTION_PHASE','offline'),'route':'B21_simple','security_boundary':False}
def dispatch(argv,*,cwd,env,timeout,kind,config=None,**unused):
 if kind not in KINDS:raise ValueError('unknown execution kind')
 if timeout<=0:raise TimeoutError('execution deadline exhausted')
 if config and config.get('mode')=='worker':raise ValueError('B21 forbids obsolete worker logon; select current/simple mode')
 work=Path(cwd).resolve();safe={name.upper():value for name,value in env.items() if name.upper() in ENV_ALLOW}
 safe.update(TEMP=str(work),TMP=str(work),TMPDIR=str(work),PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1')
 return subprocess.run(argv,cwd=work,env=safe,capture_output=True,timeout=timeout,stdin=subprocess.DEVNULL)
