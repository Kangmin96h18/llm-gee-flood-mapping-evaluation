"""Offline contract, dispatch and pixel-domain controls for main-study L3."""
import ast
import copy
import hashlib
import importlib
import json
from pathlib import Path
import tempfile
import unittest
import shutil
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

class MainL3(unittest.TestCase):
    def setUp(self):
        self.m=importlib.import_module('floodeval.l3_main')
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.work=Path(self.temp.name);(self.work/'outputs').mkdir()
        self.domains={}
        hook=patch.object(self.m,'input_domains_for',side_effect=lambda cfg:self.domains)
        hook.start();self.addCleanup(hook.stop)

    def fixture(self,contract):
        from tests.test_runner_io_main import load
        load()  # configure bundled PROJ for rasterio
        import rasterio
        from rasterio.transform import Affine
        id={'kittler_main':'L2_harvey_w1_ki','bmax_otsu':'L2_harvey_w0_bo','change_detection':'L2_harvey_w0_cd'}[contract]
        cfg=json.loads((ROOT/'tasks'/id/'public/task.json').read_text(encoding='utf-8'))
        cfg.update(width=3,height=2)
        names=['flood'] if contract=='change_detection' else ['pre_water','post_water','flood']
        outputs={};data=np.array([[0,1,2],[0,255,255]],dtype='uint8')
        self.domains={k:(data<2) for k in ('county','pre_valid','post_valid','jrc_known')}
        for name in names:
            p=self.work/'outputs'/f'{name}.tif'
            with rasterio.open(p,'w',driver='GTiff',width=3,height=2,count=1,dtype='uint8',crs=cfg['crs'],transform=Affine(*cfg['window_transform']),nodata=255) as dst:dst.write(data,1)
            outputs[name]={'name':name,'status':'completed','sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
        if contract=='change_detection':
            result=dict(status='OK',n=4,sum_d=0,sum_d2=4,mean=0,std=1,threshold=-1.5,outputs=outputs)
        else:
            date=dict(status='OK',split_index=100,threshold=-40+101*50/256,criterion=.8)
            if contract=='bmax_otsu':date.update(tile_valid_pixels=[262144]*64,tile_bmax=[.8]*64,selected_tiles=list(range(64)),pooled_histogram_counts=[64]*256)
            else:date['histogram_counts']=[1]*256
            result=dict(status='OK',pre=copy.deepcopy(date),post=copy.deepcopy(date),outputs=outputs)
            if contract=='kittler_main':result['task_id']=cfg['task_id']
        self.write(result);return cfg,result

    def write(self,result):
        (self.work/'result.json').write_text(json.dumps(result),encoding='utf-8')

    def test_all_three_valid_contracts(self):
        for c in ('kittler_main','bmax_otsu','change_detection'):
            cfg,result=self.fixture(c)
            self.assertEqual(self.m.output_problems(self.work,cfg)[0],[])

    def test_cd_accepts_flood_without_water_outputs(self):
        cfg,result=self.fixture('change_detection')
        self.assertEqual(set(self.m.output_problems(self.work,cfg)[1]['rasters']),{'flood'})

    def test_malformed_schema_rejected_without_crash(self):
        cfg,result=self.fixture('bmax_otsu')
        for value in [None,[],{},dict(result,pre=None),dict(result,outputs=[])]:
            self.write(value);self.assertTrue(self.m.output_problems(self.work,cfg)[0])

    def test_bool_indices_counts_and_nan_rejected(self):
        cfg,result=self.fixture('bmax_otsu')
        for field,value in [('split_index',True),('selected_tiles',[True]),('tile_valid_pixels',[True]*64),('criterion',float('nan'))]:
            bad=copy.deepcopy(result);bad['pre'][field]=value;self.write(bad)
            with self.subTest(field=field):self.assertTrue(self.m.output_problems(self.work,cfg)[0])

    def test_bo_tile_lengths_and_inclusive_range(self):
        cfg,result=self.fixture('bmax_otsu')
        for field in ('tile_valid_pixels','tile_bmax'):
            bad=copy.deepcopy(result);bad['pre'][field].pop();self.write(bad)
            self.assertTrue(self.m.output_problems(self.work,cfg)[0])
        cfg['threshold_range']=[result['pre']['threshold'],result['pre']['threshold']]
        self.write(result);self.assertEqual(self.m.output_problems(self.work,cfg)[0],[])

    def test_no_result_states_and_top_level_consistency(self):
        for c in ('kittler_main','bmax_otsu'):
            cfg,result=self.fixture(c);status='NO_VALID_SPLIT' if c=='kittler_main' else 'NO_BIMODAL_TILE'
            result['pre'].update(status=status,split_index=None,threshold=None,criterion=None)
            if c=='bmax_otsu':result['pre'].update(tile_bmax=[None]*64,selected_tiles=[],pooled_histogram_counts=[0]*256)
            self.write(result);self.assertTrue(self.m.output_problems(self.work,cfg)[0])
            result['status']=status;self.write(result)
            self.assertEqual(self.m.output_problems(self.work,cfg)[0],[])

    def test_wrong_grid_and_receipt_hash_rejected(self):
        cfg,result=self.fixture('change_detection')
        wrong=copy.deepcopy(cfg);wrong['window_transform'][2]+=10
        self.assertTrue(self.m.output_problems(self.work,wrong)[0])
        result['outputs']['flood']['sha256']='wrong';self.write(result)
        self.assertTrue(self.m.output_problems(self.work,cfg)[0])

    def test_comparison_covers_bo_tiles_and_objectives(self):
        cfg,result=self.fixture('bmax_otsu')
        good=self.m.compare_results(result,result,cfg);self.assertTrue(all(good.values()))
        for field in ('tile_valid_pixels','tile_bmax','selected_tiles','pooled_histogram_counts'):
            bad=copy.deepcopy(result);bad['pre'][field][0]+=1
            self.assertFalse(all(self.m.compare_results(bad,result,cfg).values()),field)
        bad=copy.deepcopy(result);bad['pre']['criterion']+=1e-7
        self.assertFalse(all(self.m.compare_results(bad,result,cfg).values()))

    def test_cd_relative_floor_tolerance(self):
        cfg,result=self.fixture('change_detection')
        bad=copy.deepcopy(result);bad['mean']=5e-10
        self.assertTrue(all(self.m.compare_results(bad,result,cfg).values()))
        bad['mean']=2e-9
        self.assertFalse(all(self.m.compare_results(bad,result,cfg).values()))

    def test_cems_below_half_is_not_applicable(self):
        county=np.ones((2,3),bool);f=np.zeros((2,3),dtype='uint8');labels=np.full((2,3),255,dtype='uint8')
        labels[0,:2]=0
        self.assertEqual(self.m.cems_metrics(f,labels,county)['status'],'not_applicable')
        labels[0,2]=0
        self.assertEqual(self.m.cems_metrics(f,labels,county)['status'],'reported')

    def test_dispatch_main_and_legacy_body_preserved(self):
        from floodeval import l3
        from floodeval.tasks import load_task
        task=load_task('L2_harvey_w0_cd')
        with patch.object(self.m,'execute',return_value=('main','execution')) as execute:
            self.assertEqual(l3.execute(task,'pass',self.work),('main','execution'))
            execute.assert_called_once()
        original=ast.parse((ROOT/'evaluator_only/overnight_20261022/l3_before.py').read_text(encoding='utf-8'))
        current=ast.parse((ROOT/'floodeval/l3.py').read_text(encoding='utf-8'))
        old={n.name:n for n in original.body if isinstance(n,ast.FunctionDef)}
        new={n.name:n for n in current.body if isinstance(n,ast.FunctionDef)}
        for name,node in old.items():
            other=copy.deepcopy(new[name])
            if name in ('execute','output_problems','public_check','hidden_grade'):
                at=1 if isinstance(other.body[0],ast.Expr) and isinstance(other.body[0].value,ast.Constant) else 0
                self.assertIsInstance(other.body[at],ast.If);other.body.pop(at)
            self.assertEqual(ast.dump(node),ast.dump(other),name)

    def test_execute_stages_only_public_inputs_and_shared_helper(self):
        from floodeval.tasks import load_task
        task=load_task('L2_harvey_w0_cd')
        code="import json\nfrom pathlib import Path\nimport runner_io_main\nPath('proof.json').write_text(json.dumps(sorted(p.name for p in Path('.').iterdir())))\n"
        work,result=self.m.execute(task,code,self.work/'version',sys.executable)
        self.assertTrue(result.ok,result.stderr_tail)
        names=json.loads((work/'proof.json').read_text())
        self.assertIn('runner_io_main.py',names);self.assertIn('task.json',names)
        self.assertNotIn('reference_outputs',names);self.assertNotIn('input_provenance.json',names)

    def test_hidden_entry_cd_boundary_exclusion_and_scalar_fault(self):
        cfg,result=self.fixture('change_detection')
        public=self.work/'task/public';public.mkdir(parents=True)
        (public/'task.json').write_text(json.dumps(cfg),encoding='utf-8')
        task=SimpleNamespace(directory=public.parent)
        ev=self.work/'private';refs=ev/'reference_outputs';refs.mkdir(parents=True)
        (refs/'result.json').write_text(json.dumps(result),encoding='utf-8')
        shutil.copyfile(self.work/'outputs/flood.tif',refs/'flood.tif')
        np.savez_compressed(ev/'cd_boundary_mask.npz',boundary=np.array([[False,True,False],[False,False,False]]))
        version=self.work/'version';shutil.copytree(self.work/'outputs',version/'work/outputs')
        shutil.copyfile(self.work/'result.json',version/'work/result.json')
        with patch.object(self.m,'load_task',return_value=task),patch.object(self.m,'evaluator_dir',return_value=ev),patch('floodeval.l3_b6.evaluate',return_value={'passed':True}):
            good=self.m.hidden_grade('fixture','pass',version)
            self.assertTrue(good['automated_checks_passed'],good)
            self.assertEqual(good['agreement']['flood']['boundary_excluded_pixels'],1)
            result['threshold']+=.01
            (version/'work/result.json').write_text(json.dumps(result),encoding='utf-8')
            bad=self.m.hidden_grade('fixture','pass',version)
            self.assertFalse(bad['automated_checks_passed'])
            import rasterio
            with rasterio.open(version/'work/outputs/flood.tif','r+') as dst:
                array=dst.read(1);array[0,0]=254;dst.write(array,1)
            invalid=self.m.hidden_grade('fixture','pass',version)
            self.assertFalse(invalid['automated_checks_passed'])
            self.assertFalse(invalid['checks']['flood_raster_equal'])

if __name__=='__main__':unittest.main()
