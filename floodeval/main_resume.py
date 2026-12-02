"""B23 DRY RUN recovery wrapper over the unchanged main_run state machine.

Completed operations are replayed from immutable records. Unknown in-flight work
is never automatically repeated. This entry is not a formal-experiment launcher.
"""
import hashlib,json,os,time
from pathlib import Path
from floodeval.main_run import run

class ResumeBlocked(RuntimeError):pass
class _AbortReplay(BaseException):pass  # Must bypass the legacy client-error handler.
def _read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def _hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def _save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():raise FileExistsError(path)
 temp=path.with_suffix(path.suffix+'.tmp')
 with temp.open('x',encoding='utf-8',newline='') as f:
  json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(temp,path)
def _workspace(root):
 root=Path(root).resolve();rows=[]
 for p in sorted(root.rglob('*')):
  if p.is_symlink() or not p.resolve().is_relative_to(root):raise ResumeBlocked('workspace contains a link/escape')
  if p.is_file():rows.append((str(p.relative_to(root)),hashlib.sha256(p.read_bytes()).hexdigest()))
 return rows

class _Journal:
 def __init__(self,root,start,wall,after_commit):
  self.root=root;self.start=start;self.wall=wall;self.after_commit=after_commit
  self.index=0;self.replayed=0;self.executed=0;self.replay_time=0.;self.first_clock=True
  self.cached=len(list(root.glob('*_done.json')))
 def clock(self):
  if self.first_clock:self.first_clock=False;return 0.
  if self.index<self.cached:return self.replay_time
  return max(0.,self.wall()-self.start)
 def perform(self,kind,payload,call):
  index=self.index;self.index+=1
  # Timeouts derive from the original deadline and are deliberately not identity.
  stable={k:v for k,v in payload.items() if k not in {'timeout','remaining'}}
  digest=_hash(stable);start=self.root/f'{index:06d}_started.json';done=self.root/f'{index:06d}_done.json'
  if done.exists():
   row=_read(done)
   if row['kind']!=kind or row['input_sha256']!=digest:raise _AbortReplay('replay sequence/input mismatch')
   self.replay_time=row['elapsed_seconds'];self.replayed+=1;return row['result']
  if start.exists():raise _AbortReplay('BLOCKED_AMBIGUOUS: started operation has no committed result')
  _save(start,{'index':index,'kind':kind,'input_sha256':digest,'input':payload,'started_utc_epoch':self.wall()})
  result=call()
  _save(done,{'index':index,'kind':kind,'input_sha256':digest,'elapsed_seconds':max(0.,self.wall()-self.start),'result':result})
  self.executed+=1
  if self.after_commit:self.after_commit(kind,index)
  return result

def run_resumable(*,provider,messages,mode,directory,workspace,public_check,probe,identity=None,wall=None,after_commit=None):
 """provider(request,index) supplies offline wire responses; callbacks are real.

 Every response must be marked simulation=True. after_commit is a trusted test
 injection hook; it is never supplied by a model. wall includes downtime.
 """
 root=Path(directory);workspace=Path(workspace);wall=wall or time.time
 identity=dict(identity or {},simulation=True,formal_experiment=False)
 context={'messages':messages,'mode':mode,'identity':identity,'workspace':_workspace(workspace),'main_run_sha256':hashlib.sha256(Path(__file__).with_name('main_run.py').read_bytes()).hexdigest(),'resume_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 root.mkdir(parents=True,exist_ok=True);manifest=root/'resume_manifest.json';digest=_hash(context)
 if manifest.exists():
  meta=_read(manifest)
  if meta['context_sha256']!=digest:raise ResumeBlocked('context/workspace/source changed since initial launch')
 else:
  meta={'context_sha256':digest,'context':context,'started_utc_epoch':wall(),'label':'DRY RUN，非实验数据','simulation':True,'formal_experiment':False};_save(manifest,meta)
 final=root/'record.json'
 if final.exists():return _read(final)
 actions=root/'actions';actions.mkdir(exist_ok=True);journal=_Journal(actions,meta['started_utc_epoch'],wall,after_commit)
 attempts=root/'attempts';attempts.mkdir(exist_ok=True);attempt=attempts/f'{len(list(attempts.iterdir())):04d}'
 class OfflineClient:
  def __init__(self):self.index=0
  def complete(self,**request):
   index=self.index;self.index+=1
   def supply():
    value=provider(request,index)
    if value.get('simulation') is not True:raise _AbortReplay('non-simulation response refused')
    return value
   return journal.perform('provider',request,supply)
 def public(code,version,remaining):
  def evaluate():
   value=dict(public_check(code,version,remaining));value['_origin_version']=str(version);return value
  return journal.perform('public',{'code':code,'version':int(version.name[1:]),'remaining':remaining},evaluate)
 def probing(code,timeout):return journal.perform('probe',{'code':code,'timeout':timeout},lambda:probe(code,timeout))
 try:record=run(OfflineClient(),messages,mode,attempt,workspace,public,probing,clock=journal.clock,identity=identity)
 except _AbortReplay as exc:
  _save(attempt/'recovery_blocked.json',{'status':'BLOCKED','reason':str(exc),'simulation':True})
  raise ResumeBlocked(str(exc)) from exc
 record.update(simulation=True,formal_experiment=False,label='DRY RUN，非实验数据',llm_api_calls=0,cost={'actual_usd':0,'source':'offline scripted responses; simulated token counters are not billed usage'},resume={'root':str(root),'completed_attempt':str(attempt),'attempts':len(list(attempts.iterdir())),'replayed_operations_this_attempt':journal.replayed,'new_operations_this_attempt':journal.executed,'total_committed_operations':len(list(actions.glob('*_done.json'))),'original_start_utc_epoch':meta['started_utc_epoch']})
 _save(final,record);return record
