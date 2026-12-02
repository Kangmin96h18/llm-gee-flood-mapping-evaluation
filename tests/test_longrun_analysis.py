import unittest,copy
from floodeval.main_analysis_v1 import weighted,analyse
def fixtures():
 plan=[];records=[]
 for candidate in ('M__P1','N__P1'):
  for level in ('L1','L2'):
   key=candidate+level;plan.append(dict(run_id=key,phase='B',candidate_id=candidate,level=level,algorithm='ki',event='harvey',window='w0',repeat=1))
   records.append(dict(run_id=key,automated_checks_passed=True,manual_review={'initial':True,'user_confirmation':True},initial_automatic_passed=True,selection_cost=1,gt={'output_available':True,'reference':{'metrics':{'f1_conservative':.8}},'run':{'metrics':{'f1_conservative':.8}}}))
 return plan,records
class AnalysisTests(unittest.TestCase):
 def test_event_weights_not_number_of_windows(self):
  rows=[dict(algorithm='ki',event=e,window=w,value=v) for e,w,v in [('a','a1',1),('a','a2',1),('a','a3',1),('b','b1',0)]]
  self.assertEqual(weighted(rows,'value'),__import__('fractions').Fraction(1,2))
 def test_pending_manual_blocks_not_false(self):
  p,r=fixtures();r[1]['manual_review']['user_confirmation']=None;x=analyse(r,p)
  self.assertEqual(x['selection']['B']['status'],'BLOCKED');self.assertIsNone(x['groups'][0]['strict_score'])
 def test_missing_planned_run_blocks(self):
  p,r=fixtures();x=analyse(r[:-1],p);self.assertIn(p[-1]['run_id'],x['missing_planned_ids']);self.assertEqual(x['selection']['B']['status'],'BLOCKED')
 def test_duplicate_id_rejected(self):
  p,r=fixtures()
  with self.assertRaises(ValueError):analyse(r+[r[0]],p)
 def test_cost_not_inferred_from_api_bill(self):
  p,r=fixtures();r[0].pop('selection_cost');r[0]['cost']={'actual_usd':0};self.assertEqual(analyse(r,p)['selection']['B']['status'],'BLOCKED')
 def test_no_output_penalty_preserved(self):
  p,r=fixtures();r[1]['gt']['output_available']=False;r[1]['gt']['run']['metrics']['f1_conservative']=None
  self.assertEqual(analyse(r,p)['groups'][0]['mean_abs_delta_f1'],.8)
 def test_initial_hidden_success_not_public_flag(self):
  p,r=fixtures();r[1]['initial_automatic_passed']=False;r[1]['first_public_pass']=True
  self.assertEqual(analyse(r,p)['groups'][0]['initial_automatic_rate'],0)
 def test_b_all_zero_blocks_progress(self):
  p,r=fixtures()
  for x in r:x['automated_checks_passed']=False
  self.assertIn('all_B_strict_scores_zero',analyse(r,p)['selection']['B']['reasons'])
 def test_records_not_modified(self):
  p,r=fixtures();before=copy.deepcopy((p,r));analyse(r,p);self.assertEqual((p,r),before)
