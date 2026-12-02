"""Model execution identity in a child only; evaluator credentials remain untouched.

This is identity separation, not an operating-system sandbox. Never put private
evaluation files in the child's public working directory.
"""
from __future__ import annotations
import json,os,runpy,subprocess,sys,time,shutil
from pathlib import Path

PROJECT='YOUR_EE_PROJECT'
ENV_ALLOW={'PATH','SYSTEMROOT','SYSTEMDRIVE','WINDIR','COMSPEC','PATHEXT','TEMP','TMP','TMPDIR','USERPROFILE','APPDATA','LOCALAPPDATA','PROJ_LIB','PROJ_DATA','GDAL_DATA','LANG','LC_ALL'}
def config_from_env(environ=None):
 env=os.environ if environ is None else environ
 mode=env.get('FLOODEVAL_IDENTITY','personal');email=env.get('FLOODEVAL_GEE_SERVICE_ACCOUNT');key=env.get('FLOODEVAL_GEE_KEY_FILE')
 if mode=='personal':
  if email or key:raise ValueError('service credentials configured but mode is not service_account; refusing fallback')
  return {'mode':'personal','deviation':'D1','project':PROJECT}
 if mode!='service_account' or not email or not key:raise ValueError('complete service account configuration required')
 p=Path(key).resolve()
 if not p.is_file():raise ValueError('service account key file unavailable; no personal fallback')
 return {'mode':mode,'email':email,'key_file':str(p),'project':PROJECT,'deviation':None}
def child_env(config,environ=None):
 env=os.environ if environ is None else environ;out={k:v for k,v in env.items() if k in ENV_ALLOW}
 out.update(PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',FLOODEVAL_IDENTITY_CONFIG=json.dumps(config))
 return out
def install_ee_identity(ee,config):
 if config['mode']=='personal':return
 credentials=ee.ServiceAccountCredentials(config['email'],config['key_file'])
 if getattr(credentials,'service_account_email',config['email'])!=config['email']:raise ValueError('service account key identity mismatch; no fallback')
 original=ee.Initialize
 def initialize(*args,**kwargs):
  if kwargs.get('project',PROJECT)!=PROJECT:raise ValueError('model GEE project must match registered project')
  kwargs['credentials']=credentials;kwargs['project']=PROJECT
  # No positional credentials or alternate credentials accepted.
  return original(**kwargs)
 ee.Initialize=initialize
 ee.Authenticate=lambda *a,**k:(_ for _ in ()).throw(RuntimeError('interactive authentication disabled for model worker'))
 # Initialize lazily when a GEE helper requests it; pure L1 code stays offline.
def run_program(code,workdir,*,inputs=None,timeout_s=60,python=None,extra_env=None,tail_chars=4000,identity=None,windows=None):
 from floodeval.main_simple_run import run_program as simple_run
 return simple_run(code,workdir,inputs=inputs,timeout_s=timeout_s,python=python,extra_env=extra_env,tail_chars=tail_chars,identity=identity,windows=windows)

if __name__=='__main__':
 raise SystemExit('B21: use main_simple_run.run_program; this module only configures identity')
