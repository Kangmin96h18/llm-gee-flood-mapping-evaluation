"""Separate-process entry for private pure-function checks or GEE instrumentation."""
import argparse,hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from floodeval.tasks import evaluator_dir

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['functions','instrument']);p.add_argument('source');p.add_argument('config');p.add_argument('output');p.add_argument('--seconds',type=float,default=1200);a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text(encoding='utf-8'));source=Path(a.source);output=Path(a.output);started=time.perf_counter()
    if a.mode=='functions':
        try:
            from floodeval.l3_functions import load_without_flow,evaluate_cases
            result=evaluate_cases(load_without_flow(source),cfg['contract'])
        except Exception as error:result={'passed':False,'error':type(error).__name__+': '+str(error)}
        result.update(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),task_id=cfg['task_id'],elapsed_seconds=time.perf_counter()-started)
        with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    else:
        # The legacy CLI now shares the same B34 typed/locked worker adapter.
        # Frozen historical probes remain importable only for reproducing audits.
        from floodeval.main_worker_evaluation import evaluate_instrument,copy_public_helpers
        copy_public_helpers(source.parent,output)
        result=evaluate_instrument(source.read_bytes().decode('utf-8'),cfg,output,evaluator_dir(cfg['task_id']),timeout=a.seconds)
        with (output.parent/'instrument_result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print('B6_WORKER_RESULT '+json.dumps(result),flush=True)
    sys.exit(0 if result['passed'] else 1)
