"""Main-study L3 contracts. Legacy L3 stays in l3.py behind the absent-contract path."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any
import numpy as np
from floodeval import metrics
from floodeval.checks import CheckResult, NO_CODE_FEEDBACK
from floodeval.sandbox import run_program
from floodeval.tasks import evaluator_dir,load_task

CONTRACTS={'kittler_main','bmax_otsu','change_detection'}
DATES=('pre','post')

def contract_for(cfg):
    value=cfg.get('contract')
    if value not in CONTRACTS:raise ValueError(f'unsupported main-study L3 contract: {value!r}')
    return value

def output_names(cfg):
    return ('flood',) if contract_for(cfg)=='change_detection' else ('pre_water','post_water','flood')

def input_domains_for(cfg):
    with np.load(evaluator_dir(cfg['task_id'])/'input_domains.npz') as data:
        return {k:data[k] for k in ('county','pre_valid','post_valid','jrc_known')}

def mask_completeness(result,rasters,domains,cfg):
    """B5: only input domains and OK states; return counts, never reference values."""
    shape=domains['county'].shape
    if any(domains[k].shape!=shape or domains[k].dtype!=np.bool_ for k in ('county','pre_valid','post_valid','jrc_known')):raise ValueError('invalid input-domain cache')
    required={};county=domains['county']
    if cfg['contract']=='change_detection':
        if result.get('status')=='OK':required['flood']=county&domains['pre_valid']&domains['post_valid']&domains['jrc_known']
    else:
        ok={d:isinstance(result.get(d),dict) and result[d].get('status')=='OK' for d in DATES}
        for d in DATES:
            if ok[d]:required[d+'_water']=county&domains[d+'_valid']
        if all(ok.values()):required['flood']=county&domains['pre_valid']&domains['post_valid']&domains['jrc_known']
    counts={}
    for name,domain in required.items():
        if name not in rasters or rasters[name].shape!=shape:raise ValueError('raster/input-domain grid mismatch')
        counts[name]=int((domain&~np.isin(rasters[name],(0,1))).sum())
    return counts

def _num(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
def _int(v):return isinstance(v,int) and not isinstance(v,bool)
def _close(a,b,tol,relative=False):
    if a is None or b is None:return a is None and b is None
    return _num(a) and _num(b) and abs(a-b)<=tol*(max(1,abs(b)) if relative else 1)

def execute(task,code,version_dir,python=None):
    contract_for(task.meta)
    work=Path(version_dir)/'work'
    work.mkdir(parents=True,exist_ok=False)
    for item in (task.directory/'public').iterdir():
        if not item.is_file():raise ValueError('public task inputs must be regular files')
        shutil.copyfile(item,work/item.name)
    shutil.copyfile(task.directory.parent/'_main_shared/runner_io_main.py',work/'runner_io_main.py')
    execution=run_program(code,work,timeout_s=task.timeout_s+30,python=python,
                          extra_env={'FLOODEVAL_DEADLINE':str(time.time()+task.timeout_s)},tail_chars=6000)
    with (Path(version_dir)/'execution_budget.json').open('x',encoding='utf-8') as f:
        json.dump({'elapsed_seconds':execution.duration_s,'source_sha256':hashlib.sha256(code.encode('utf-8')).hexdigest()},f)
    return work,execution

def _fields(obj,expected,label,problems):
    if not isinstance(obj,dict):
        problems.append(f'{label} must be an object');return False
    if set(obj)!=set(expected):problems.append(f'{label} must contain exactly {sorted(expected)}')
    return True

def _hist(value,label,problems):
    if not isinstance(value,list) or len(value)!=256 or not all(_int(x) and x>=0 for x in value):
        problems.append(f'{label} must contain 256 non-negative JSON integer counts')

def schema_problems(result,cfg):
    c=contract_for(cfg);problems=[]
    fields={'status','n','sum_d','sum_d2','mean','std','threshold','outputs'} if c=='change_detection' else {'status','pre','post','outputs'}
    if c=='kittler_main':fields.add('task_id')
    if not _fields(result,fields,'result.json',problems):return problems
    if c=='kittler_main' and result.get('task_id')!=cfg['task_id']:problems.append('task_id does not match the task')
    if c=='change_detection':
        n=result.get('n');status=result.get('status')
        if not _int(n) or not 0<=n<=cfg['width']*cfg['height']:problems.append('n must be a JSON integer in the window pixel range')
        for key in ('sum_d','sum_d2'):
            if not _num(result.get(key)):problems.append(f'{key} must be finite')
        if _num(result.get('sum_d2')) and result['sum_d2']<0:problems.append('sum_d2 must be non-negative')
        if status=='OK':
            if not _int(n) or n<=0:problems.append('OK requires n > 0')
            for key in ('mean','std','threshold'):
                if not _num(result.get(key)):problems.append(f'{key} must be finite for OK')
            if _num(result.get('std')) and result['std']<0:problems.append('std must be non-negative')
        elif status=='NO_VALID_PIXELS':
            if n!=0 or result.get('sum_d')!=0 or result.get('sum_d2')!=0:problems.append('NO_VALID_PIXELS requires n and both sums zero')
            if any(result.get(k) is not None for k in ('mean','std','threshold')):problems.append('NO_VALID_PIXELS requires null mean/std/threshold')
        else:problems.append('status must be OK or NO_VALID_PIXELS')
    else:
        absent='NO_VALID_SPLIT' if c=='kittler_main' else 'NO_BIMODAL_TILE'
        for date in DATES:
            d=result.get(date)
            fields={'status','split_index','threshold','criterion'}
            fields.update({'histogram_counts'} if c=='kittler_main' else {'tile_valid_pixels','tile_bmax','selected_tiles','pooled_histogram_counts'})
            if not _fields(d,fields,date,problems):continue
            key='histogram_counts' if c=='kittler_main' else 'pooled_histogram_counts'
            _hist(d.get(key),date+'.'+key,problems)
            if c=='bmax_otsu':
                valid=d.get('tile_valid_pixels');bm=d.get('tile_bmax');selected=d.get('selected_tiles')
                if not isinstance(valid,list) or len(valid)!=64 or not all(_int(x) and 0<=x<=262144 for x in valid):problems.append(f'{date}.tile_valid_pixels must be 64 JSON integers in [0,262144]')
                if not isinstance(bm,list) or len(bm)!=64 or not all(x is None or _num(x) for x in bm):problems.append(f'{date}.tile_bmax must be 64 finite numbers/nulls')
                if not isinstance(selected,list) or not all(_int(x) and 0<=x<64 for x in selected):problems.append(f'{date}.selected_tiles must be JSON integer indices in [0,63]')
                elif selected!=sorted(set(selected)):problems.append(f'{date}.selected_tiles must be ascending and unique')
                if d.get('status')==absent and selected!=[]:problems.append(f'{date}: no bimodal tile requires empty selected_tiles')
                if d.get('status')=='OK' and selected==[]:problems.append(f'{date}: OK requires selected tiles')
            if d.get('status')=='OK':
                s,t=d.get('split_index'),d.get('threshold');h=cfg['histogram']
                if not _int(s) or not 0<=s<=254:problems.append(f'{date}.split_index must be a JSON integer in [0,254]')
                elif not _close(t,h['min']+(s+1)*(h['max']-h['min'])/h['bins'],1e-12):problems.append(f'{date}: threshold must equal edge(split_index+1)')
                if not _num(t) or not cfg['threshold_range'][0]<=t<=cfg['threshold_range'][1]:problems.append(f'{date}: threshold outside inclusive threshold_range')
                if not _num(d.get('criterion')):problems.append(f'{date}.criterion must be finite')
            elif d.get('status')==absent:
                if any(d.get(k) is not None for k in ('split_index','threshold','criterion')):problems.append(f'{date}: split fields must be null for {absent}')
            else:problems.append(f'{date}.status must be OK or {absent}')
        statuses=[(result.get(date) or {}).get('status') if isinstance(result.get(date),dict) else None for date in DATES]
        expected='OK' if statuses==['OK','OK'] else absent
        if result.get('status')!=expected:problems.append('top-level status disagrees with date statuses')
    if not isinstance(result.get('outputs'),dict) or set(result['outputs'])!=set(output_names(cfg)):
        problems.append(f'outputs must map exactly {list(output_names(cfg))} to receipts')
    return problems

def output_problems(work,cfg):
    import rasterio
    work=Path(work);contract_for(cfg)
    path=work/'result.json'
    if not path.exists():return ['result.json was not written'],{}
    try:
        result=json.loads(path.read_text(encoding='utf-8'),parse_constant=lambda t:(_ for _ in ()).throw(ValueError(t)))
    except (ValueError,OSError) as e:return [f'result.json is not valid strict JSON: {e}'],{}
    problems=schema_problems(result,cfg)
    if not isinstance(result,dict):return problems,{}
    outputs=result.get('outputs') if isinstance(result.get('outputs'),dict) else {}
    rasters={}
    for name in output_names(cfg):
        path=work/'outputs'/f'{name}.tif';receipt=outputs.get(name)
        if not path.exists():problems.append(f'{name}.tif was not exported');continue
        if not isinstance(receipt,dict) or receipt.get('status')!='completed':problems.append(f'outputs.{name} is not a completed receipt')
        elif receipt.get('sha256')!=hashlib.sha256(path.read_bytes()).hexdigest():problems.append(f'outputs.{name} hash does not match exported file')
        try:
            with rasterio.open(path) as src:
                grid=(src.width,src.height)==(cfg['width'],cfg['height']) and list(src.transform)[:6]==cfg['window_transform'] and str(src.crs)==cfg['crs'] and src.count==1 and src.dtypes[0]=='uint8' and src.nodata==255
                data=src.read(1)
        except (OSError,rasterio.errors.RasterioError) as e:
            problems.append(f'{name}.tif could not be read: {e}');continue
        if not grid:problems.append(f'{name}.tif does not match frozen grid / dtype / NoData')
        if not np.isin(data,(0,1,2,255)).all():problems.append(f'{name}.tif has invalid encoded values')
        rasters[name]=data
    if cfg['contract']=='kittler_main':
        for date in DATES:
            d=result.get(date);data=rasters.get(date+'_water')
            if isinstance(d,dict) and d.get('status')=='OK' and data is not None and not (data==0).any():problems.append(f'{date}_water.tif has no classified zeros')
    violations={}
    try:
        violations=mask_completeness(result,rasters,input_domains_for(cfg),cfg)
        problems += [f'B5 {name}: {count} pixels violate mask completeness' for name,count in violations.items() if count]
    except (OSError,KeyError,ValueError):problems.append('B5 input-domain check could not be completed')
    return problems,{'result':result,'rasters':rasters,'mask_violations':violations}

def public_check(task,code,version_dir,python=None):
    if code is None:return CheckResult(False,False,NO_CODE_FEEDBACK,{'reason':'no_code'})
    work,execution=execute(task,code,version_dir,python)
    cfg=json.loads((task.directory/'public/task.json').read_text(encoding='utf-8'))
    problems,_=output_problems(work,cfg);passed=execution.ok and not problems
    lines=[f"Status: {'PASSED' if passed else 'FAILED'}",f'Execution: {"completed" if execution.ok else "failed"}',f'Public check results: {"PASS" if passed else "FAIL"}']
    lines += ['- '+p for p in problems]
    if not execution.ok and execution.stderr_tail.strip():lines.append('stderr (tail):\n'+execution.stderr_tail[-3000:])
    return CheckResult(passed,execution.ok,'\n'.join(lines),{'execution':execution.to_dict(),'problems':problems})

def compare_results(result,ref,cfg):
    """Only registered scalar/discrete tolerances; exported receipt bytes are per run."""
    c=contract_for(cfg);checks={'status_equal':result.get('status')==ref['status']}
    if c=='change_detection':
        checks['n_equal']=_int(result.get('n')) and result['n']==ref['n']
        for key in ('mean','std','threshold'):checks[key+'_equal']=_close(result.get(key),ref[key],1e-9,True)
    else:
        for date in DATES:
            a=result.get(date) or {};b=ref[date]
            if not isinstance(a,dict):a={}
            for key in ('status','split_index','histogram_counts') if c=='kittler_main' else ('status','split_index','tile_valid_pixels','selected_tiles','pooled_histogram_counts'):
                checks[date+'_'+key+'_equal']=a.get(key)==b[key]
            for key,tol in (('threshold',1e-12),('criterion',1e-9)):checks[date+'_'+key+'_equal']=_close(a.get(key),b[key],tol)
            if c=='bmax_otsu':
                bm=a.get('tile_bmax')
                checks[date+'_tile_bmax_equal']=isinstance(bm,list) and len(bm)==64 and all(_close(x,y,1e-9) for x,y in zip(bm,b['tile_bmax']))
    return checks

def cems_metrics(flood,labels,county):
    domain=county & np.isin(labels,(0,1));count=int(county.sum())
    coverage=int(domain.sum())/count if count else 0
    if coverage<0.5:return {'status':'not_applicable','coverage':coverage,'reason':'coverage_below_50_percent'}
    return {'status':'reported','coverage':coverage,'metrics':metrics.compare(np.where(flood==255,2,flood),labels,domain)}

def hidden_grade(task_id,code,version_dir,python=None):
    import rasterio
    task=load_task(task_id);ev=evaluator_dir(task_id);work=Path(version_dir)/'work'
    cfg=json.loads((task.directory/'public/task.json').read_text(encoding='utf-8'))
    if code is None or not work.exists():return {'execution_ok':False,'strict_success':False,'reason':'no_code_or_not_run'}
    problems,got=output_problems(work,cfg)
    ref_dir=ev/'reference_outputs';ref=json.loads((ref_dir/'result.json').read_text(encoding='utf-8'))
    out={'execution_ok':(work/'result.json').exists(),'public_problems':problems,'method_audit_passed':None,
         'checks':compare_results(got.get('result',{}),ref,cfg),'agreement':{}}
    county=None
    for name in output_names(cfg):
        with rasterio.open(ref_dir/f'{name}.tif') as src:expected=src.read(1)
        county=expected!=255
        mine=got.get('rasters',{}).get(name)
        if mine is None or mine.shape!=expected.shape or not np.isin(mine,(0,1,2,255)).all():out['checks'][name+'_raster_equal']=False;continue
        compare=np.ones(expected.shape,bool);excluded=0
        if cfg['contract']=='change_detection':
            with np.load(ev/'cd_boundary_mask.npz') as data:boundary=data['boundary']
            if boundary.shape!=expected.shape:raise ValueError('CD boundary mask grid mismatch')
            compare &= ~boundary;excluded=int(boundary.sum())
        mismatches=int(((mine!=expected)&compare).sum())
        out['checks'][name+'_raster_equal']=mismatches==0
        out['agreement'][name]={'mismatch_pixels':mismatches,'boundary_excluded_pixels':excluded,
             'vs_reference':metrics.compare(np.where(mine==255,2,mine),expected,compare&np.isin(expected,(0,1)))}
    labels=ev/'cems_labels_window.tif';flood=got.get('rasters',{}).get('flood')
    out['vs_cems']={'status':'not_applicable','reason':'no_reference_coverage_file'}
    if labels.exists() and flood is not None and county is not None and flood.shape==county.shape and np.isin(flood,(0,1,2,255)).all():
        with rasterio.open(labels) as src:out['vs_cems']=cems_metrics(flood,src.read(1),county)
    from floodeval.l3_b6 import evaluate as evaluate_b6
    out['b6']=evaluate_b6(task_id,code,version_dir,python) if not problems and all(out['checks'].values()) else {'passed':False,'reason':'normal output checks failed; expensive instrumentation skipped'}
    out['checks']['b6_passed']=out['b6']['passed']
    out['automated_checks_passed']=not problems and all(out['checks'].values())
    out['strict_success']=bool(out['execution_ok'] and out['automated_checks_passed'])
    out['strict_success_note']='pending manual method audit (method_audit_passed)'
    return out
