"""B21 probe: existing AST allowlist plus current-user audit bootstrap."""
import json,shutil,subprocess,sys,time
from pathlib import Path
from floodeval.main_simple_dispatch import dispatch,config_from_env,audit_summary
from floodeval.main_path_check_v2 import scan_source

def execute_probe(code,work,python,timeout,*,before_gee_run,env=None,windows=None):
 from floodeval.main_probe_b27 import validate
 from floodeval.main_identity import child_env,config_from_env as identity_config
 validate(code);review=scan_source(code,work)
 if not review['passed']:raise ValueError('static_path_review_failed')
 work=Path(work).resolve();work.mkdir(parents=True,exist_ok=False)
 (work/'probe.py').write_text(code,encoding='utf-8',newline='')
 (work/'static_path_review.json').write_text(json.dumps(review,indent=2),encoding='utf-8')
 for source,name in [('main_probe_b27.py','_probe_driver.py'),('main_identity.py','_identity_worker.py'),('main_audit_guard.py','_audit_guard.py')]:shutil.copyfile(Path(__file__).with_name(source),work/name)
 entry=work/'_probe_entry.py';entry.write_text("import os,json,ee,numpy,rasterio\nfrom pathlib import Path\nfrom _identity_worker import install_ee_identity\nfrom _probe_driver import worker\ninstall_ee_identity(ee,json.loads(os.environ.pop('FLOODEVAL_IDENTITY_CONFIG')))\nfrom _audit_guard import install\ninstall(Path.cwd())\nworker('probe.py')\n",encoding='utf-8')
 before_gee_run(work/'probe.py');start=time.monotonic()
 try:
  proc=dispatch([str(python),'-B','-s','-X','utf8',str(entry)],cwd=work,env=env or child_env(identity_config()),timeout=min(60,timeout),kind='probe',config=windows or config_from_env())
  out=proc.stdout.decode('utf-8','replace') if isinstance(proc.stdout,bytes) else proc.stdout;err=proc.stderr.decode('utf-8','replace') if isinstance(proc.stderr,bytes) else proc.stderr
  result={'ok':proc.returncode==0,'returncode':proc.returncode,'stdout':out[-8000:],'stderr':err[-8000:],'timeout':False}
 except subprocess.TimeoutExpired:result={'ok':False,'timeout':True,'error':'probe deadline exceeded'}
 result.update(elapsed_seconds=time.monotonic()-start,execution_route='B21_simple_current_user_audit',audit_log=str(work/'audit_events.jsonl'))
 result['audit_review']=audit_summary(work)
 if not result['audit_review']['passed']:result['ok']=False;result['error']='runtime_audit_failed'
 (work/'probe_result.json').write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8');return result
