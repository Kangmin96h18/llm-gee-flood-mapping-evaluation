"""Private B6 orchestration with code-bound evidence and a cumulative version budget."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
from floodeval.tasks import load_task
from floodeval.sandbox import _ENV_ALLOW

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2)

def evaluate(task_id,code,version_dir,python=None):
    version=Path(version_dir);task=load_task(task_id);cfgpath=task.directory/'public/task.json';cfg=read(cfgpath)
    root=version/'b6';root.mkdir(exist_ok=True)
    source=root/'candidate.py';code_hash=hashlib.sha256(code.encode('utf-8')).hexdigest()
    if source.exists():
        if sha(source)!=code_hash:return {'passed':False,'reason':'B6 evidence/source mismatch'}
    else:
        with source.open('x',encoding='utf-8',newline='') as f:f.write(code)
    for p in (task.directory/'public').iterdir():
        if not (root/p.name).exists():shutil.copyfile(p,root/p.name)
    if not (root/'runner_io_main.py').exists():shutil.copyfile(task.directory.parent/'_main_shared/runner_io_main.py',root/'runner_io_main.py')
    budget=version/'execution_budget.json'
    if not budget.exists():return {'passed':False,'reason':'missing normal execution budget evidence'}
    base=read(budget)
    if base.get('source_sha256')!=code_hash:return {'passed':False,'reason':'normal execution/source mismatch'}
    used=float(base['elapsed_seconds']);records={}
    worker=Path(__file__).with_name('l3_b6_worker.py')
    def invoke(mode,output,seconds):
        command=[python or sys.executable,'-B','-X','utf8',str(worker),mode,str(source),str(cfgpath),str(output),'--seconds',str(seconds)]
        started=time.perf_counter()
        try:
            env={k:v for k,v in os.environ.items() if k in _ENV_ALLOW}
            env.update(PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1')
            proc=subprocess.run(command,capture_output=True,timeout=max(seconds,0.001),stdin=subprocess.DEVNULL,env=env)
            info={'returncode':proc.returncode,'elapsed_seconds':time.perf_counter()-started,'timed_out':False}
            stdout=proc.stdout.decode('utf-8','replace');stderr=proc.stderr.decode('utf-8','replace')
        except subprocess.TimeoutExpired as error:
            info={'returncode':None,'elapsed_seconds':time.perf_counter()-started,'timed_out':True}
            stdout=(error.stdout or b'').decode('utf-8','replace');stderr=(error.stderr or b'').decode('utf-8','replace')
        with (root/(mode+'_console.log')).open('x',encoding='utf-8') as f:f.write(json.dumps(command)+'\n'+stdout+'\n'+stderr+'\n'+json.dumps(info)+'\n')
        save(root/(mode+'_execution.json'),info)
        return info
    for mode in ('functions','instrument'):
        path=root/('functions_result.json' if mode=='functions' else 'instrument_result.json')
        if not path.exists():
            remaining=task.timeout_s-used
            if remaining<=0:return {'passed':False,'reason':'shared 20-minute version budget exhausted','records':records}
            if mode=='instrument':
                work=root/'instrument_work';work.mkdir(exist_ok=False)
                for p in (task.directory/'public').iterdir():shutil.copyfile(p,work/p.name)
                shutil.copyfile(task.directory.parent/'_main_shared/runner_io_main.py',work/'runner_io_main.py')
                output=work
            else:output=path
            execution=invoke(mode,output,remaining)
            if path.exists() and read(path).get('framework_pending'):
                return {'passed':None,'framework_pending':True,'status':'FRAMEWORK_PENDING','records':records,'detail':read(path)}
            if execution['returncode']!=0 or not path.exists():
                return {'passed':False,'reason':mode+' execution failed','execution':execution,'records':records,'detail':read(path) if path.exists() else None}
        record=read(path)
        if record.get('source_sha256')!=code_hash or record.get('task_id')!=task_id:
            return {'passed':False,'reason':mode+' evidence binding failed','records':records}
        timing=root/(mode+'_execution.json')
        records[mode]=record;used+=float(read(timing)['elapsed_seconds'] if timing.exists() else record['elapsed_seconds'])
        if not record.get('passed'):return {'passed':False,'records':records,'elapsed_seconds':used}
    return {'passed':used<=task.timeout_s,'records':records,'elapsed_seconds':used,'budget_seconds':task.timeout_s}
