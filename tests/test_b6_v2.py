import copy, importlib, json, tempfile, unittest
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin

class B6V2(unittest.TestCase):
    def setUp(self):
        self.m = importlib.import_module('floodeval.l3_instrument_v2')
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.ev=Path(self.tmp.name)/'ev'; self.ev.mkdir(); self.work=Path(self.tmp.name)/'work'; self.work.mkdir()
        (self.ev/'reference_outputs').mkdir(); (self.work/'outputs').mkdir()
        self.cfg={'contract':'kittler_main','threshold_range':[-30,-5]}
        self.ref={'pre':{'histogram_counts':[10,20]+[0]*254},'post':{'histogram_counts':[20,10]+[0]*254}}
        (self.ev/'reference_outputs/result.json').write_text(json.dumps(self.ref))
        domains={k:np.ones((2,3),bool) for k in ('county','pre_valid','post_valid','jrc_known')}; domains['permanent']=np.zeros((2,3),bool)
        np.savez(self.ev/'input_domains.npz',**domains)
        evidence={'vv':{}}
        for d in ('pre','post'):
            p=self.ev/(d+'.tif'); self.raster(p,np.array([[-30,-20,0],[-30,-20,0]],np.float64)); evidence['vv'][d]={'path':str(p)}
        (self.ev/'reference_manifest.json').write_text(json.dumps({'input_evidence':evidence}))
        for n in ('pre_water','post_water','flood'): self.raster(self.ev/'reference_outputs'/(n+'.tif'),np.zeros((2,3),np.uint8))
    @staticmethod
    def raster(path,array):
        with rasterio.open(path,'w',driver='GTiff',width=3,height=2,count=1,dtype=array.dtype,transform=from_origin(10,20,10,10),crs='EPSG:5070') as ds:ds.write(array,1)
    def observe(self,p,date):
        return [x[1] for x in p.mutate({'VV':[[self.m.EDGES[i],n] for i,n in enumerate(self.ref[date]['histogram_counts'])]})['VV']]
    def wrapped(self,p):
        return p.wrap(lambda counts,edges,rng:dict(status='OK',threshold=-20,split_index=100,criterion=.5))
    def outputs(self,returns,*,wrong_result=False,constant_raster=False):
        result=copy.deepcopy(returns)
        if wrong_result:result['pre']['threshold']=-20
        (self.work/'result.json').write_text(json.dumps(result))
        for date in ('pre','post'):
            f=returns[date]; a=np.full((2,3),2,np.uint8) if f['status']!='OK' else (np.array([[-30,-20,0]]*2)<f['threshold']).astype('uint8')
            if constant_raster:a=np.zeros((2,3),np.uint8)
            self.raster(self.work/'outputs'/(date+'_water.tif'),a)
        flood=np.full((2,3),2,np.uint8)
        if all(returns[d]['status']=='OK' for d in ('pre','post')):
            vv=np.array([[-30,-20,0]]*2);flood=((vv<returns['post']['threshold'])&~(vv<returns['pre']['threshold'])).astype('uint8')
        self.raster(self.work/'outputs/flood.tif',np.zeros((2,3),np.uint8) if constant_raster else flood)
    def execute(self,order):
        p=self.m.Probe(self.cfg,self.ev); call=self.wrapped(p); counts={}; returns={}
        if order=='immediate':
            for d in ('pre','post'):returns[d]=call(self.observe(p,d),self.m.EDGES,self.cfg['threshold_range'])
        else:
            for d in ('pre','post'):counts[d]=self.observe(p,d)
            dates=['post','pre'] if order=='reverse' else ['pre','post']
            if order=='repeat':dates=['pre','pre','post','post']
            for d in dates:returns[d]=call(counts[d],self.m.EDGES,self.cfg['threshold_range'])
        self.outputs(returns);return p,returns
    def test_positive_orders_and_repeat(self):
        for order in ('immediate','batch','reverse','repeat'):
            with self.subTest(order=order):
                p,_=self.execute(order); checks=p.validate_outputs(self.work);self.assertTrue(all(checks.values()),checks)
    def test_original_reproduces_batch_order_bug(self):
        old=importlib.import_module('floodeval.l3_instrument');p=old.Probe(self.cfg,self.ev);call=self.wrapped(p)
        a=self.observe(p,'pre');b=self.observe(p,'post');call(a,self.m.EDGES,self.cfg['threshold_range'])
        with self.assertRaisesRegex(AssertionError,'no observed histogram'):call(b,self.m.EDGES,self.cfg['threshold_range'])
    def test_forged_modified_and_constant_statistics_rejected(self):
        for kind in ('no_observation','modified','constant_original'):
            with self.subTest(kind=kind):
                p=self.m.Probe(self.cfg,self.ev);call=self.wrapped(p)
                a=p.expected['pre'][:] if kind=='no_observation' else self.observe(p,'pre')
                if kind=='modified':a[0]+=1
                if kind=='constant_original':a=self.ref['pre']['histogram_counts'][:]
                with self.assertRaises(AssertionError):call(a,self.m.EDGES,self.cfg['threshold_range'])
    def test_missing_date_rejected(self):
        p=self.m.Probe(self.cfg,self.ev);self.wrapped(p)(self.observe(p,'pre'),self.m.EDGES,self.cfg['threshold_range'])
        (self.work/'result.json').write_text('{}');self.assertFalse(all(p.validate_outputs(self.work).values()))
    def test_unused_return_and_constant_raster_rejected(self):
        for kw in ({'wrong_result':True},{'constant_raster':True}):
            with self.subTest(kw=kw):
                p,returns=self.execute('batch');self.outputs(returns,**kw);self.assertFalse(all(p.validate_outputs(self.work).values()))
    def test_observation_reuse_does_not_forge_other_date_coverage(self):
        p=self.m.Probe(self.cfg,self.ev);call=self.wrapped(p);a=self.observe(p,'pre')
        call(a,self.m.EDGES,self.cfg['threshold_range']);call(a,self.m.EDGES,self.cfg['threshold_range'])
        (self.work/'result.json').write_text('{}');self.assertFalse(all(p.validate_outputs(self.work).values()))
    def test_bo_batch_reverse_and_repeated_observations(self):
        raw=self.ev/'raw';(raw/'work').mkdir(parents=True)
        manifest=json.loads((self.ev/'reference_manifest.json').read_text());manifest['GEE_runs']={'primary1':str(raw)}
        (self.ev/'reference_manifest.json').write_text(json.dumps(manifest))
        for d in ('pre','post'):
            payload={'tiles':[{'counts':self.ref[d]['histogram_counts'],'valid_pixels':40,'tile_pixels':64}]}
            (raw/'work'/(d+'_tile_inputs.json')).write_text(json.dumps(payload))
        cfg=dict(self.cfg,contract='bmax_otsu')
        for dates in [('pre','post'),('post','pre'),('pre','pre','post','post')]:
            with self.subTest(dates=dates):
                p=self.m.Probe(cfg,self.ev)
                for d in ('pre','post'):self.observe(p,d);p.mutate(40)
                call=p.wrap(lambda payload:dict(status='OK',selected_tiles=[0],tile_bmax=[.9],split_index=100,threshold=-20,criterion=.5))
                returns={d:call(copy.deepcopy(p.expected[d])) for d in dates}
                self.outputs(returns);checks=p.validate_outputs(self.work);self.assertTrue(all(checks.values()),checks)
    def test_cd_repeated_observation_and_forgery(self):
        ref={'n':6,'threshold':0.0};(self.ev/'reference_outputs/result.json').write_text(json.dumps(ref))
        cfg={'contract':'change_detection','k':2}
        p=self.m.Probe(cfg,self.ev);p.mutate({'n':6,'sum':0,'sum2':0})
        call=p.wrap(lambda n,s,s2,k:dict(status='OK',mean=s/n,std=0,threshold=0))
        forced=call(7,1,1,2);call(7,1,1,2)
        (self.work/'result.json').write_text(json.dumps(forced));self.raster(self.work/'outputs/flood.tif',np.ones((2,3),np.uint8))
        checks=p.validate_outputs(self.work);self.assertTrue(all(checks.values()),checks)
        with self.assertRaises(AssertionError):call(8,1,1,2)
