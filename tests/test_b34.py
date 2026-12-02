import ast,copy,importlib,json,math,socket,tempfile,threading,unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]

class B34Tests(unittest.TestCase):
 def test_cd_all_original_cases_three_forms(self):
  from floodeval.l3_functions import evaluate_cases
  import types
  for form in (dict,tuple,list):
   def cd(n,s,s2,k):
    if n==0:v=['NO_VALID_PIXELS',None,None,None]
    else:
     mean=s/n;std=math.sqrt(max(0,s2/n-mean*mean));v=['OK',mean,std,mean-k*std]
    return dict(zip(('status','mean','std','threshold'),v)) if form is dict else form(v)
   result=evaluate_cases(types.SimpleNamespace(cd_threshold=cd),'change_detection')
   self.assertEqual(result['total'],11);self.assertTrue(result['passed'],result)
 def test_shapes_order_nonfinite_and_other_contracts(self):
  from floodeval.l3_functions import compare
  good={'status':'OK','mean':1.,'std':2.,'threshold':5.}
  for got in [('OK',1,2,5),['OK',1,2,5],good]:self.assertEqual(compare(got,good,'change_detection',{}),[])
  for bad in [('OK',1,2),('OK',1,2,5,6),(1,'OK',2,5),['OK',1,float('nan'),5],dict(good,extra=0),{'status':'OK','mean':1,'std':2},'OK',None]:
   self.assertTrue(compare(bad,good,'change_detection',{}),repr(bad))
  ki={'status':'OK','split_index':1,'threshold':2,'criterion':3}
  self.assertTrue(compare(list(ki.values()),ki,'kittler_main',{}))
  self.assertTrue(compare(dict(ki,extra=1),ki,'kittler_main',{}))
  self.assertTrue(compare(dict(ki,pooled_histogram_counts=[]),ki,'bmax_otsu',{}))
 def test_wire_types_and_five_actual_dict_subclass_definitions(self):
  from floodeval.b34_types import pack_return,unpack_return,restore_return,cd_mapping
  values={'status':'OK','mean':1.,'std':2.,'threshold':5.};forced=dict(values,threshold=9.)
  objects=[values,tuple(values.values()),list(values.values())]
  records=json.loads((ROOT/'evaluator_only/stage2_sealed/s38_b34_20261030/return_type_manual_resolutions.json').read_text('utf-8'))
  seen=set()
  for row in records:
   if row['reviewed_type']!='dict_subclass' or row['run_id'] in seen:continue
   seen.add(row['run_id']);text=row['evidence'][0]['text'];ns={'Any':Any,'_RESULT_KEYS':tuple(values)}
   exec(compile(text,'saved_class_definition','exec'),ns)
   cls=ns[ast.parse(text).body[0].name]
   natural=cls(**values);objects.append(natural)
  self.assertEqual(len(seen),5)
  for natural in objects:
   packed=pack_return(natural);decoded=unpack_return(json.loads(json.dumps(packed)))
   self.assertEqual(cd_mapping(decoded),values)
   restored=restore_return(natural,forced)
   self.assertIs(type(restored),type(natural));self.assertEqual(cd_mapping(restored),forced)
   self.assertEqual(cd_mapping(natural),values)
   if isinstance(natural,dict) and type(natural) is not dict:
    self.assertEqual(restored[3],9.)
    if '__iter__' in type(natural).__dict__:self.assertEqual(list(restored),list(forced.values()))
 def probe(self,contract='bmax_otsu'):
  from floodeval.l3_instrument_b34 import Probe
  task={'bmax_otsu':'bo','change_detection':'cd','kittler_main':'ki'}[contract]
  ev=ROOT/'evaluator_only'/('L2_harvey_w0_'+task)
  if task=='ki':ev=ev/'reference_versions/asset_20261027'
  cfg=json.loads((ROOT/'tasks'/('L2_harvey_w0_'+task)/'public/task.json').read_text('utf-8'))
  return Probe(cfg,ev)
 def test_feature_collection_metadata_and_exact_tile_flow(self):
  from floodeval.l3_instrument_v2 import EDGES
  p=self.probe();tiles=[]
  for i,t in enumerate(p.expected['pre']['tiles']):
   # Use original input; the expected payload has already been shifted.
   manifest=json.loads((p.ev/'reference_manifest.json').read_text('utf-8'))
  raw=json.loads((Path(manifest['GEE_runs']['primary1'])/'work/pre_tile_inputs.json').read_text('utf-8'))
  for i,t in enumerate(raw['tiles']):
   tiles.append({'type':'Feature','id':str(i),'geometry':{'type':'Point','coordinates':[i,30]},'properties':{'tile_id':i,'VV_count':t['valid_pixels'],'VV_histogram':[[EDGES[j],n] for j,n in enumerate(t['counts'])]}})
  original={'type':'FeatureCollection','features':tiles,'crs':{'code':5070},'transform':[30,0,1,0,-30,2]}
  changed=p.mutate(original)
  self.assertEqual(changed['crs'],original['crs']);self.assertEqual(changed['transform'],original['transform'])
  for a,b in zip(original['features'],changed['features']):
   self.assertEqual(a['geometry'],b['geometry']);self.assertEqual(a['id'],b['id']);self.assertEqual(a['properties']['tile_id'],b['properties']['tile_id'])
  self.assertEqual(len({f['properties']['tile_id'] for f in changed['features']}),64)
  natural={'status':'OK','selected_tiles':[0],'tile_bmax':[],'split_index':100,'threshold':-20,'criterion':.5}
  call=p.wrap(lambda payload:natural)
  call(copy.deepcopy(p.expected['pre']))
  wrong=copy.deepcopy(p.expected['pre']);wrong['tiles'][0]['valid_pixels']+=1
  with self.assertRaisesRegex(AssertionError,'tile argument'):call(wrong)
 def test_unknown_wrapper_is_pending_not_partial_observation(self):
  from floodeval.l3_instrument_b34 import FrameworkPending
  p=self.probe();before=(len(p.numbers),len(p.histograms))
  with self.assertRaises(FrameworkPending):p.mutate({'VV_count':40,'mystery':{'coordinates':[10,20]}})
  self.assertEqual((len(p.numbers),len(p.histograms)),before)
 def test_cd_probe_preserves_tuple_and_list(self):
  p=self.probe('change_detection');n=p.reference['n'];p.mutate({'n':n,'sum':0,'sum2':1})
  for cls in (tuple,list):
   forced=p.wrap(lambda n,s,s2,k:cls(('OK',0,1,2)))(n+1,1,2,p.cfg['k'])
   self.assertIs(type(forced),cls);self.assertEqual(forced[3],math.floor(p.reference['threshold'])+2.25)
 def test_rpc_concurrency_ids_and_failed_begin_are_recorded(self):
  from floodeval.main_worker_entry_b34 import Channel
  from floodeval.main_worker_session import TraceConnection,recv_json,send_json
  listener=socket.socket();listener.settimeout(3);listener.bind(('127.0.0.1',0));listener.listen(1)
  a=socket.create_connection(listener.getsockname(),timeout=3);b,_=listener.accept();listener.close()
  a.settimeout(5);b.settimeout(5)
  a.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1);b.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
  with tempfile.TemporaryDirectory() as d:
   c=Channel(a);server=TraceConnection(b,Path(d)/'trace.jsonl');errors=[]
   def serve():
    try:
     for i in range(160):
      msg=recv_json(server);send_json(server,{'echo':msg['values']})
    except Exception as e:errors.append(e)
   t=threading.Thread(target=serve);t.start()
   def client(j):
    try:
     for i in range(20):self.assertEqual(c.exchange({'op':'begin_call','values':[j,i]})['echo'],[j,i])
    except Exception as e:errors.append(e)
   workers=[threading.Thread(target=client,args=(i,)) for i in range(8)]
   for x in workers:x.start()
   for x in workers:x.join()
   t.join();self.assertEqual(errors,[])
   rows=[json.loads(x) for x in (Path(d)/'trace.jsonl').read_text('utf-8').splitlines()]
   self.assertEqual(len(rows),320);self.assertEqual(len({r['payload']['request_id'] for r in rows[::2]}),160)
   for req,rep in zip(rows[::2],rows[1::2]):
    self.assertEqual(rep['payload']['reply_to'],req['payload']['request_id']);self.assertIn('thread_id',req['payload'])
   # Receive the complete arguments before any handler can reject them.
   from floodeval.main_worker_entry_b34 import send
   send(a,{'request_id':161,'thread_id':123,'op':'begin_call','values':['bad',1,2]});recv_json(server)
   self.assertEqual(json.loads((Path(d)/'trace.jsonl').read_text('utf-8').splitlines()[-1])['payload']['values'],['bad',1,2])
   server.close()
  a.close();b.close()

 def test_typed_returns_through_real_functions_worker(self):
  from floodeval.main_worker_evaluation import evaluate_functions
  for kind in ('tuple','list'):
   source='''import math
def cd_threshold(n,s,s2,k):
 if n==0:v=['NO_VALID_PIXELS',None,None,None]
 else:
  m=s/n;sd=math.sqrt(max(0,s2/n-m*m));v=['OK',m,sd,m-k*sd]
 return KIND(v)
'''.replace('KIND',kind)
   with tempfile.TemporaryDirectory(dir=ROOT/'evaluator_only/_tmp_s26_20261027') as tmp:
    work=Path(tmp)/'functions_work'
    r=evaluate_functions(source,{'task_id':'synthetic','contract':'change_detection'},work,timeout=20,identity={'mode':'personal'})
    self.assertTrue(r['passed'],r);self.assertEqual(r['total'],11)
    trace=[json.loads(x) for x in Path(r['worker_session']['rpc_trace']).read_text('utf-8').splitlines()]
    returns=[x['payload']['got'] for x in trace if 'got' in x['payload']]
    self.assertEqual(len(returns),11);self.assertTrue(all(x['kind']==kind for x in returns))

 def test_unrecognized_wrapper_reports_framework_pending(self):
  from floodeval import main_worker_evaluation as m
  from floodeval.l3_instrument_b34 import FrameworkPending
  p=self.probe()
  def fake(code,cfg,work,handler,**kw):
   try:handler({'op':'mutate','value':{'unknown':{'x':[10,20]}}},None)
   except FrameworkPending:return {'child_ok':False,'handler_error_type':'FrameworkPending','error':'FrameworkPending: unknown'}
   self.fail('unsupported wrapper accepted')
  with tempfile.TemporaryDirectory() as tmp,patch.object(m,'run_session',fake),patch.object(m,'Probe',return_value=p):
   r=m.evaluate_instrument('not executed',p.cfg,tmp,p.ev)
  self.assertIsNone(r['passed']);self.assertTrue(r['framework_pending']);self.assertEqual(r['trace']['calls'],[])

 def test_makeup_keeps_both_budgets(self):
  spec=importlib.util.spec_from_file_location('s38_run_test',ROOT/'evaluator_only/stage2_sealed/s38_b34_20261030/s38_run.py')
  module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
  self.assertEqual(module.remaining(1100,1000,50),50)
  self.assertEqual(module.remaining(100,2650,40),10)
  self.assertLess(module.remaining(1190,200,11),0)

if __name__=='__main__':unittest.main(verbosity=2)
