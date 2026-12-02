"""Main-study input identity and output encoding; entirely offline."""
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT=Path(__file__).resolve().parents[1]
HELPER=ROOT/'tasks/_main_shared/runner_io_main.py'
META=ROOT/'evaluator_only/county_asset_assessment/runs/run3_20261022T062716_079365Z/asset_metadata.json'

def load():
    spec=importlib.util.spec_from_file_location('test_main_helper',HELPER)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

class MainHelper(unittest.TestCase):
    def setUp(self):
        self.m=load()
        self.meta=json.loads(META.read_text(encoding='utf-8'))
        self.task=json.loads((ROOT/'tasks/L3_harris/public/task.json').read_text(encoding='utf-8'))
        self.task.update(county_asset_id=self.m.COUNTY_ASSET_ID,county_asset_band='b1')

    def test_import_does_not_import_or_initialize_ee(self):
        with patch.dict(sys.modules,{'ee':None}):
            m=load()
        self.assertEqual(m._STATE,{})

    def test_registered_metadata_accepted(self):
        self.m.validate_county_metadata(self.meta,self.task)

    def test_metadata_mutations_rejected(self):
        for field,value in [('width',10157),('height',7443)]:
            bad=copy.deepcopy(self.meta);bad['bands'][0]['grid']['dimensions'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):self.m.validate_county_metadata(bad,self.task)
        for key,value in [('crsCode','EPSG:4326'),('affineTransform',{'scaleX':10,'translateX':3780,'scaleY':-10,'translateY':788420})]:
            bad=copy.deepcopy(self.meta);bad['bands'][0]['grid'][key]=value
            with self.subTest(field=key),self.assertRaises(ValueError):self.m.validate_county_metadata(bad,self.task)
        for key,value in [('id','other'),('pyramidingPolicy','MEAN')]:
            bad=copy.deepcopy(self.meta);bad['bands'][0][key]=value
            with self.subTest(field=key),self.assertRaises(ValueError):self.m.validate_county_metadata(bad,self.task)
        bad=copy.deepcopy(self.meta);bad['updateTime']='changed'
        with self.assertRaises(ValueError):self.m.validate_county_metadata(bad,self.task)

    def test_missing_optional_update_time_accepted(self):
        self.meta.pop('updateTime',None)
        self.m.validate_county_metadata(self.meta,self.task)

    def test_wrong_asset_or_band_rejected_before_initialize(self):
        for field in ('county_asset_id','county_asset_band'):
            task=dict(self.task);task[field]='wrong';self.m._STATE={'task':task}
            fake=Mock()
            with patch.dict(sys.modules,{'ee':fake}),self.assertRaises(ValueError):self.m.get_inputs()
            fake.Initialize.assert_not_called()

    def test_startup_checks_metadata_before_image_use(self):
        fake=Mock();bad=copy.deepcopy(self.meta);bad['bands'][0]['grid']['dimensions']['width']=1
        fake.data.getAsset.return_value=bad;self.m._STATE={'task':self.task}
        with patch.dict(sys.modules,{'ee':fake}),self.assertRaises(ValueError):self.m.get_inputs()
        fake.Image.assert_not_called()

    def test_inputs_are_cached_per_process_and_jrc_unchanged(self):
        fake=Mock();fake.data.getAsset.return_value=self.meta;self.m._STATE={'task':self.task}
        with patch.dict(sys.modules,{'ee':fake}):
            a=self.m.get_inputs();b=self.m.get_inputs()
        fake.data.getAsset.assert_called_once_with(self.m.COUNTY_ASSET_ID)
        fake.Initialize.assert_called_once_with(project='YOUR_EE_PROJECT')
        fake.ImageCollection.assert_called_once_with('JRC/GSW1_4/YearlyHistory')
        fake.Filter.eq.assert_called_once_with('year',2016)
        self.assertEqual(set(a),{'county_mask','jrc_waterclass','jrc_valid_obs'})
        self.assertIsNot(a,b)

    def test_download_uses_task_window_not_hardcoded(self):
        image=Mock();image.getDownloadURL.return_value='https://example.invalid'
        t=dict(self.task,width=3,height=2,window_transform=[10,0,8890,0,-10,783300])
        with patch.object(self.m.urllib.request,'urlopen') as request:
            request.return_value.__enter__.return_value.read.return_value=b'bytes'
            self.assertEqual(self.m._download(image,t),b'bytes')
        self.assertEqual(image.getDownloadURL.call_args.args[0]['dimensions'],'3x2')
        self.assertEqual(image.getDownloadURL.call_args.args[0]['crs_transform'],t['window_transform'])

    def test_save_encoding_and_receipt(self):
        import numpy as np
        import rasterio
        from rasterio.transform import Affine
        class Image:
            def __init__(self,v,mask=True):
                if isinstance(v,Image): self.v,self.m=v.v,v.m
                else:self.v=np.broadcast_to(v,(2,3));self.m=np.broadcast_to(mask,(2,3))
            def mask(self):return Image(self.m)
            def unmask(self,x):return Image(np.where(self.m,self.v,x))
            def gt(self,x):return Image(self.v>x)
            def eq(self,x):return Image(self.v==x)
            def neq(self,x):return Image(self.v!=x)
            def And(self,x):return Image(self.v.astype(bool)&x.v.astype(bool))
            def where(self,test,x):return Image(np.where(test.v,x,self.v))
            def toUint8(self):return Image(self.v.astype('uint8'))
            def bandNames(self):
                obj=Mock();obj.size.return_value.getInfo.return_value=1;return obj
        task=dict(self.task,width=3,height=2,allowed_outputs=['flood'])
        ee=Mock();ee.Image=Image
        self.m._STATE={'task':task,'ee':ee}
        county=Image([[1,1,1],[1,0,0]],[[1,1,1],[1,0,0]])
        image=Image([[0,1,0],[1,9,0]],[[1,1,0],[1,1,1]])
        def download(encoded,t):
            with rasterio.MemoryFile() as mem:
                with mem.open(driver='GTiff',width=3,height=2,count=1,dtype='uint8',crs=t['crs'],transform=Affine(*t['window_transform'])) as dst:dst.write(encoded.v,1)
                return mem.read()
        with tempfile.TemporaryDirectory() as directory:
            self.m.OUTPUT_DIR=Path(directory)/'outputs'
            with patch.object(self.m,'get_inputs',return_value={'county_mask':county}),patch.object(self.m,'_download',side_effect=download):
                receipt=self.m.save_raster(image,'flood')
                with rasterio.open(receipt['path']) as src:
                    self.assertEqual(src.read(1).tolist(),[[0,1,2],[1,255,255]])
                    self.assertEqual(src.nodata,255)
                self.assertEqual(receipt['value_counts'],{'0':1,'1':2,'2':1,'255':2})
                with self.assertRaises(ValueError):self.m.save_raster(image,'flood')
                with self.assertRaises(ValueError):self.m.save_raster(image,'pre_water')

if __name__=='__main__':unittest.main()
