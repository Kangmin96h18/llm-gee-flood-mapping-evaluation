"""B20 v2 private B6 counterfactual probe: alter observed reduction replies and function returns.

This executes a diagnostic copy, not a scored scientific result. Actual replies,
injected replies, function arguments/returns and raster checks stay evaluator-side.
"""
import ast,copy,hashlib,json,math,os,sys,time
from collections import Counter
from pathlib import Path
import numpy as np
from floodeval.tasks import evaluator_dir
from floodeval.l3_functions import FUNCTIONS

EDGES=[-40+i*50/256 for i in range(257)]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def shifted(counts):
    out=list(map(int,counts))
    if any(out):
        donor=max(range(len(out)),key=out.__getitem__);receiver=0 if donor!=0 else 1
        out[donor]-=1;out[receiver]+=1
    return out
def signature(counts):return tuple(map(int,counts))
def count_shift(value):return max(int(value)-1,0)

class Probe:
    def __init__(self,cfg,ev):
        self.cfg=cfg;self.ev=Path(ev);self.contract=cfg['contract'];self.calls=[];self.replies=[]
        self.histograms=[];self.numbers=[];self.depth=0;self.matches=[]
        self.reference=read(self.ev/'reference_outputs/result.json')
        self.expected={}
        if self.contract=='kittler_main':
            self.expected={d:shifted(self.reference[d]['histogram_counts']) for d in ('pre','post')}
        elif self.contract=='bmax_otsu':
            manifest=read(self.ev/'reference_manifest.json');work=Path(manifest['GEE_runs']['primary1'])/'work'
            for date in ('pre','post'):
                payload=read(work/(date+'_tile_inputs.json'))
                for tile in payload['tiles']:
                    tile['counts']=shifted(tile['counts']);tile['valid_pixels']=count_shift(tile['valid_pixels'])
                self.expected[date]=payload

    def mutate(self,value):
        if isinstance(value,list) and len(value)==256 and all(isinstance(p,list) and len(p)==2 and p[0]==EDGES[i] for i,p in enumerate(value)):
            counts=shifted([p[1] for p in value]);self.histograms.append(counts)
            return [[EDGES[i],n] for i,n in enumerate(counts)]
        if isinstance(value,dict):return {k:self.mutate(v) for k,v in value.items()}
        if isinstance(value,list):
            if not value:self.histograms.append([0]*256)
            return [self.mutate(v) for v in value]
        if value is None:
            self.histograms.append([0]*256);self.numbers.append(0);return None
        if isinstance(value,(float,int)) and not isinstance(value,bool):
            changed=value+1 if self.contract=='change_detection' else count_shift(value)
            self.numbers.append(changed);return changed
        return value

    def wrap(self,function):
        def call(*args,**kwargs):
            if self.depth:return function(*args,**kwargs)
            import inspect
            bound=inspect.signature(function).bind(*args,**kwargs);bound.apply_defaults()
            values=list(bound.arguments.values());date=None
            if self.contract=='kittler_main':
                counts,edges,rng=values
                matches=[d for d,x in self.expected.items() if counts==x]
                assert len(matches)==1 and edges==EDGES and rng==self.cfg['threshold_range'],'B6 GEE histogram argument flow'
                date=matches[0];assert signature(counts) in map(signature,self.histograms),'B6 no observed histogram for call'
            elif self.contract=='bmax_otsu':
                payload=values[0];matches=[d for d,x in self.expected.items() if payload==x]
                assert len(matches)==1,'B6 GEE tile argument flow';date=matches[0]
                available=Counter(map(signature,self.histograms));needed=Counter(signature(t['counts']) for t in payload['tiles'])
                # Multiple empty tiles may all originate as null reductions.
                for key,n in needed.items():assert available[key]>=n or (not any(key) and available[key]),'B6 unobserved tile histogram'
                assert all(t['valid_pixels'] in self.numbers for t in payload['tiles']),'B6 unobserved valid counts'
            else:
                n,s,s2,k=values
                assert n==self.reference['n']+1 and k==self.cfg['k'],'B6 count/k argument flow'
                assert all(v in self.numbers for v in (n,s,s2)),'B6 unobserved CD statistics'
            self.depth+=1
            try:natural=function(*args,**kwargs)
            finally:self.depth-=1
            forced=copy.deepcopy(natural)
            if self.contract=='change_detection':
                forced.update(status='OK',threshold=math.floor(self.reference['threshold'])+2.25)
            elif self.contract=='kittler_main' and date=='post':
                forced.update(status='NO_VALID_SPLIT',split_index=None,threshold=None,criterion=None)
            else:
                split=100 if date=='pre' else 120
                forced.update(status='OK',split_index=split,threshold=EDGES[split+1],criterion=.5)
                if self.contract=='bmax_otsu' and not forced['selected_tiles']:
                    forced['selected_tiles']=[next(i for i,t in enumerate(values[0]['tiles']) if 2*t['valid_pixels']>=t['tile_pixels'])]
            self.calls.append({'date':date,'arguments':copy.deepcopy(values),'natural_return':natural,'injected_return':forced})
            # B20: retain observations; mark only this call's matched evidence.
            # Reuse is allowed, so "consumption" records a use, not deletion.
            self.matches.append({'call_index':len(self.calls)-1,'date':date,
                'histogram_indices':[i for i,h in enumerate(self.histograms)
                    if (h==values[0] if self.contract=='kittler_main' else
                        any(h==t['counts'] for t in values[0]['tiles']) if self.contract=='bmax_otsu' else False)],
                'number_indices':[i for i,n in enumerate(self.numbers)
                    if (n in values[:3] if self.contract=='change_detection' else
                        any(n==t['valid_pixels'] for t in values[0]['tiles']) if self.contract=='bmax_otsu' else False)]})
            return copy.deepcopy(forced)
        return call

    def validate_outputs(self,work):
        import rasterio
        result=read(work/'result.json');checks={};domains=dict(np.load(self.ev/'input_domains.npz'))
        evidence=read(self.ev/'reference_manifest.json')['input_evidence']
        vv={}
        for date in ('pre','post'):
            with rasterio.open(evidence['vv'][date]['path']) as src:vv[date]=src.read(1)
        county=domains['county'];both=county&domains['pre_valid']&domains['post_valid']
        def encode(pred,valid):return np.where(~county,255,np.where(valid,pred.astype('uint8'),2)).astype('uint8')
        expected={}
        if self.contract=='change_detection':
            checks['required_observation_called']=len(self.calls)>=1
            if not self.calls:return {'one_call':False}
            forced=self.calls[0]['injected_return']
            checks['return_used_in_result']=all(result.get(k)==v for k,v in forced.items())
            expected['flood']=encode(((vv['post']-vv['pre'])<forced['threshold'])&~domains['permanent'],both&domains['jrc_known'])
        else:
            checks['required_date_coverage']=len(self.calls)>=2 and {c['date'] for c in self.calls}=={'pre','post'}
            if not checks['required_date_coverage']:return checks
            calls={c['date']:c for c in self.calls};ok={}
            for date,call in calls.items():
                forced=call['injected_return'];ok[date]=forced['status']=='OK'
                checks[date+'_return_used_in_result']=all(result.get(date,{}).get(k)==v for k,v in forced.items())
                pred=vv[date]<forced['threshold'] if ok[date] else np.zeros(county.shape,bool)
                valid=county&domains[date+'_valid'] if ok[date] else np.zeros(county.shape,bool)
                expected[date+'_water']=encode(pred,valid)
            classified=both&domains['jrc_known'] if all(ok.values()) else np.zeros(county.shape,bool)
            expected['flood']=encode((expected['post_water']==1)&(expected['pre_water']==0)&~domains['permanent'],classified)
        changes=0
        for name,expected_array in expected.items():
            with rasterio.open(work/'outputs'/f'{name}.tif') as src:got=src.read(1)
            with rasterio.open(self.ev/'reference_outputs'/f'{name}.tif') as src:original=src.read(1)
            checks[name+'_return_used_in_raster']=bool(np.array_equal(got,expected_array))
            changes+=int((expected_array!=original).sum())
        checks['probe_is_nonvacuous']=changes>0
        return checks

def run_probe(source,work,cfg,ev,seconds=1200,identity='see evaluator execution-account record'):
    """Work has only public task.json/helper; all trace/certificates go in its parent."""
    import ee
    source=Path(source);work=Path(work);probe=Probe(cfg,ev)
    tree=ast.parse(source.read_text(encoding='utf-8'));name=FUNCTIONS[cfg['contract']]
    rewritten=[];found=False
    for node in tree.body:
        rewritten.append(node)
        if isinstance(node,ast.FunctionDef) and node.name==name:
            found=True;rewritten.extend(ast.parse(f'{name} = _private_b6_wrap({name})').body)
    assert found,'B6 required top-level function missing'
    tree.body=rewritten;ast.fix_missing_locations(tree)
    original_getinfo=ee.ComputedObject.getInfo
    def observed(self):
        value=original_getinfo(self)
        if 'Image.reduceRegion' in self.serialize():
            changed=probe.mutate(copy.deepcopy(value));probe.replies.append({'actual':value,'injected':changed});return changed
        return value
    original_cwd=Path.cwd();original_path=list(sys.path);started=time.perf_counter()
    try:
        os.chdir(work);sys.path.insert(0,str(work));os.environ['FLOODEVAL_DEADLINE']=str(time.time()+seconds)
        ee.ComputedObject.getInfo=observed
        namespace={'__name__':'__main__','__file__':str(source),'_private_b6_wrap':probe.wrap}
        exec(compile(tree,str(source),'exec'),namespace)
        checks=probe.validate_outputs(work)
        result={'passed':bool(checks) and all(checks.values()),'checks':checks,'source_sha256':digest(source),'task_id':cfg['task_id'],
                'elapsed_seconds':time.perf_counter()-started,'GEE_reduction_replies_observed':len(probe.replies),'calls':len(probe.calls),
                'identity':identity,'probe_only':True}
    except Exception as error:
        import traceback;traceback.print_exc()
        result={'passed':False,'source_sha256':digest(source),'task_id':cfg['task_id'],'elapsed_seconds':time.perf_counter()-started,
                'error':type(error).__name__+': '+str(error),'identity':identity,'probe_only':True}
    finally:
        ee.ComputedObject.getInfo=original_getinfo;os.chdir(original_cwd);sys.path[:]=original_path
    with (work.parent/'instrument_trace.json').open('x',encoding='utf-8') as f:json.dump({'replies':probe.replies,'calls':probe.calls},f,allow_nan=False)
    with (work.parent/'instrument_result.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print('B6_INSTRUMENT '+json.dumps(result),flush=True)
    return result
