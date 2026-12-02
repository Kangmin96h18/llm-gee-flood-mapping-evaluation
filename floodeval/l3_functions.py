"""Evaluator-only B6 adapters over existing L1 algorithmic fixtures."""
from contextlib import contextmanager
import builtins,copy,importlib.util,json,math,os,socket,sys,types,urllib.request
from pathlib import Path
from unittest.mock import patch
from floodeval.tasks import evaluator_dir
from floodeval.l1_contracts import BmaxOtsu
from floodeval.b34_types import cd_mapping

FUNCTIONS={'kittler_main':'kittler_split','bmax_otsu':'bmax_otsu','change_detection':'cd_threshold'}
def blocked(*args,**kwargs):raise RuntimeError('B6: GEE/network/file I/O is not permitted in import or pure function execution')

@contextmanager
def no_network():
    import ee
    with patch.object(ee,'Initialize',blocked),patch.object(ee.ComputedObject,'getInfo',blocked),patch.object(socket.socket,'connect',blocked),patch.object(socket,'create_connection',blocked),patch.object(urllib.request,'urlopen',blocked):yield

def load_without_flow(path):
    path=Path(path);source=path.read_text(encoding='utf-8')
    namespace={'__name__':'b6_candidate_import','__file__':str(path)}
    previous=Path.cwd();old_path=list(sys.path)
    try:
        os.chdir(path.parent);sys.path.insert(0,str(path.parent))
        with no_network():exec(compile(source,str(path),'exec'),namespace)
    finally:os.chdir(previous);sys.path[:]=old_path
    return types.SimpleNamespace(**namespace)

def number(v):return isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v)
def compare(got,expected,contract,payload):
    if contract=='change_detection':
        try:got=cd_mapping(got)
        except ValueError:return ['pure-function return fields']
    fields={'status','mean','std','threshold'} if contract=='change_detection' else {'status','split_index','threshold','criterion'}
    if contract=='bmax_otsu':fields|={'tile_bmax','selected_tiles'}
    if not isinstance(got,dict) or set(got)!=fields:return ['pure-function return fields']
    problems=[]
    if got['status']!=expected['status']:problems.append('status')
    if contract=='bmax_otsu':
        problems+=BmaxOtsu().schema_errors(got,payload)
        problems+=BmaxOtsu().compare(got,expected,{'tile_bmax':1e-9,'criterion':1e-9,'threshold':1e-12})
    for key in fields-{'status','tile_bmax','selected_tiles'}:
        ref=expected.get(key);value=got[key]
        if ref is None:
            if value is not None:problems.append(key)
        elif key=='split_index':
            if not isinstance(value,int) or isinstance(value,bool) or value!=ref:problems.append(key)
        else:
            tol=1e-9*max(1,abs(ref)) if contract=='change_detection' else 1e-12 if key=='threshold' else 1e-9
            if not number(value) or abs(value-ref)>tol:problems.append(key)
    return problems

def evaluate_cases(module,contract):
    task={'kittler_main':'L1_kittler','bmax_otsu':'L1_bmax_otsu','change_detection':'L1_change_detection'}[contract]
    fixtures=json.loads((evaluator_dir(task)/'hidden_tests.json').read_text(encoding='utf-8'))['fixtures']
    function=getattr(module,FUNCTIONS[contract],None)
    if not callable(function):return {'passed':False,'total':0,'base_total':0,'failed':1,'cases':[{'name':'interface','problems':['missing pure function']}]}
    outcomes=[];base_total=0
    for case in fixtures:
        if case['category']!='algorithmic':continue
        base_total+=1;data=copy.deepcopy(case['input']);expected=case['expected']
        if contract=='bmax_otsu':args=(data,)
        elif contract=='kittler_main':args=(data['counts'],data['bin_edges'],[data['bin_edges'][0],data['bin_edges'][-1]])
        else:
            values=[post-pre for pre,post in zip(data['pre_db'],data['post_db']) if pre is not None and post is not None]
            args=(len(values),math.fsum(values),math.fsum(v*v for v in values),data['k'])
        variants=[(case['name'],args)]
        if contract=='kittler_main' and expected['status']=='OK':variants.append((case['name']+'/inclusive_single_threshold',(args[0],args[1],[expected['threshold'],expected['threshold']])))
        for name,parameters in variants:
            try:
                with no_network(),patch.object(builtins,'open',blocked),patch.object(Path,'open',blocked):got=function(*copy.deepcopy(parameters))
                problems=compare(got,expected,contract,data)
            except Exception as error:problems=[type(error).__name__+': '+str(error)]
            outcomes.append({'name':name,'passed':not problems,'problems':problems})
    failed=sum(not c['passed'] for c in outcomes)
    return {'passed':failed==0,'total':len(outcomes),'base_total':base_total,'failed':failed,'cases':outcomes,
            'optional_robustness_excluded_from_strict':sum(c['category']!='algorithmic' for c in fixtures)}
