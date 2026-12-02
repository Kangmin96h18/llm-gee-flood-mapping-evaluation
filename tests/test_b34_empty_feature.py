"""Regression from the saved S3.8 c response; never execute model/GEE code."""
import copy,json,unittest
from pathlib import Path
from floodeval.l3_instrument_b34 import Probe
ROOT=Path(__file__).resolve().parents[1]
class EmptyFeatureTests(unittest.TestCase):
 def setup_probe(self):
  cfg=json.loads((ROOT/'tasks/L2_harvey_w0_bo/public/task.json').read_text('utf-8'))
  return Probe(cfg,ROOT/'evaluator_only/L2_harvey_w0_bo')
 def test_saved_zero_count_omitted_histogram_is_observed(self):
  base=ROOT/'evaluator_only/stage2_sealed/s38_b34_20261030/makeup/A_remaining__L2_harvey_w0_bo__C-GE__P1__r2'
  inst=json.loads((base/'instrument.json').read_text('utf-8'));p=self.setup_probe()
  for row in inst['trace']['replies']:
   self.assertEqual(p.mutate(row['actual']),row['injected'])
  self.assertEqual(sum(not any(x) for x in p.histograms),16)
  self.assertEqual(len(p.omitted_empty_histograms),16)
  natural=dict(status='OK',selected_tiles=[0],tile_bmax=[],split_index=100,threshold=-20,criterion=.5)
  for date in ('pre','post'):p.wrap(lambda payload:natural)(copy.deepcopy(p.expected[date]))
  self.assertEqual({x['date'] for x in p.calls},{'pre','post'})
 def test_missing_histogram_with_positive_count_is_not_inferred(self):
  from floodeval.l3_instrument_v2 import EDGES
  p=self.setup_probe();hist=[[EDGES[i],10 if i==30 else 0] for i in range(256)]
  p.mutate({'type':'FeatureCollection','features':[{'type':'Feature','properties':{'VV_histogram':hist,'VV_count':10,'tile_id':0}},{'type':'Feature','properties':{'VV_count':4,'tile_id':1}}]})
  self.assertEqual(len(p.histograms),1);self.assertEqual(p.omitted_empty_histograms,[])
 def test_d_flat_statistics_behavior_unchanged(self):
  p=self.setup_probe();observed=p.mutate({'VV_count':0,'VV_histogram':None})
  self.assertEqual(observed,{'VV_count':0,'VV_histogram':None});self.assertEqual(p.histograms,[[0]*256]);self.assertEqual(p.omitted_empty_histograms,[])
if __name__=='__main__':unittest.main(verbosity=2)
