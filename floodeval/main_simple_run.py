"""B21 normal-program runner: copied inputs, current user, audited child."""
import json,os,shutil,subprocess,sys,time
from pathlib import Path,PureWindowsPath
from floodeval.main_simple_dispatch import dispatch,config_from_env,audit_summary
from floodeval.main_path_check_v2 import scan_source

def prepare_runtime(work):
 for source,name in [('main_identity.py','_identity_worker.py'),('main_audit_guard.py','_audit_guard.py'),('main_simple_entry.py','_simple_entry.py')]:
  shutil.copyfile(Path(__file__).with_name(source),Path(work)/name)

def run_program(code,workdir,*,inputs=None,timeout_s=60,python=None,extra_env=None,tail_chars=4000,identity=None,windows=None):
 from floodeval.main_identity import child_env,config_from_env as identity_config
 from floodeval.sandbox import ExecResult
 work=Path(workdir).resolve();work.mkdir(parents=True,exist_ok=True)
 cfg=identity if identity is not None else identity_config();review=scan_source(code,work)
 (work/'static_path_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2),encoding='utf-8')
 (work/'solution.py').write_text(code,encoding='utf-8',newline='')
 if not review['passed']:
  message='static_path_review_failed';(work/'stderr.log').write_text(message);(work/'stdout.log').write_text('')
  return ExecResult(126,False,0.,'',message)
 for name,data in (inputs or {}).items():
  path=PureWindowsPath(name);p=(work/name).resolve()
  if path.drive or path.root or '..' in path.parts or not p.is_relative_to(work):raise ValueError('input escapes work directory')
  p.parent.mkdir(parents=True,exist_ok=True)
  p.write_bytes(data) if isinstance(data,bytes) else p.write_text(data,encoding='utf-8')
 (work/'identity.json').write_text(json.dumps({k:v for k,v in cfg.items() if k!='key_file'}),encoding='utf-8')
 prepare_runtime(work);env=child_env(cfg);env.update({k:v for k,v in (extra_env or {}).items() if k in {'FLOODEVAL_DEADLINE','PROJ_LIB','PROJ_DATA'}})
 started=time.monotonic();timed=False
 try:
  p=dispatch([python or sys.executable,'-B','-s','-X','utf8',str(work/'_simple_entry.py'),'solution.py'],cwd=work,env=env,timeout=timeout_s,kind='normal',config=windows or config_from_env())
  code=p.returncode;out=p.stdout;err=p.stderr
 except subprocess.TimeoutExpired as e:code=None;out=e.stdout or b'';err=e.stderr or b'';timed=True
 out=out.decode('utf-8','replace');err=err.decode('utf-8','replace')
 audit=audit_summary(work);(work/'audit_review.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
 if code==0 and not audit['passed']:code=126;err+='\nruntime_audit_failed: denied access or missing audit evidence'
 (work/'stdout.log').write_text(out,encoding='utf-8');(work/'stderr.log').write_text(err,encoding='utf-8')
 return ExecResult(code,timed,time.monotonic()-started,out[-tail_chars:],err[-tail_chars:])
