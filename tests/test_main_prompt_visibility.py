import json,tempfile,unittest
from pathlib import Path
from floodeval.tasks import ROOT,load_task,TaskPacket
from floodeval.main_prompts import build,prepare_workspace
from floodeval.main_run import read_file
class PromptVisibilityTests(unittest.TestCase):
 def test_groundtruth_mentions_block_prompt(self):
  with tempfile.TemporaryDirectory(dir=ROOT/'evaluator_only/_tmp_longrun_20261027') as tmp:
   p=Path(tmp);(p/'card.md').write_text('CEMS diagnostic',encoding='utf-8')
   task=TaskPacket('synthetic','L1',p,{'card':'card.md'})
   for condition in ('P1','P4'):
    with self.assertRaisesRegex(ValueError,'BLOCKED_B13'):build(task,condition)
 def test_reviewed_w0_cards_render_all_conditions(self):
  for tid in ('L2_harvey_w0_bo','L2_harvey_w0_cd'):
   for i in range(1,7):self.assertEqual(build(load_task(tid),f'P{i}')['condition'],f'P{i}')
 def test_blocked_card_is_not_copied_to_workspace(self):
  temp=ROOT/'evaluator_only/_tmp_longrun_20261027'
  with tempfile.TemporaryDirectory(dir=temp) as tmp:
   target=Path(tmp)/'visible'
   p=Path(tmp);(p/'card.md').write_text('CEMS diagnostic',encoding='utf-8')
   task=TaskPacket('synthetic','L1',p,{'card':'card.md'})
   with self.assertRaisesRegex(ValueError,'BLOCKED_B13'):prepare_workspace(task,'P1',target)
   self.assertFalse(target.exists())
 def test_each_condition_exposes_only_its_examples(self):
  temp=ROOT/'evaluator_only/_tmp_longrun_20261027';temp.mkdir(exist_ok=True);task=load_task('L1_kittler_main')
  with tempfile.TemporaryDirectory(dir=temp) as tmp:
   for i,n in enumerate([0,1,3,0,1,3],1):
    work=prepare_workspace(task,f'P{i}',Path(tmp)/f'P{i}')
    self.assertEqual(len(list(work.glob('demo_*.md'))),n)
    prompt=build(task,f'P{i}');text=prompt['messages'][1]['content']
    for name in ('E1','E2','E3'):
     expected=n==3 or (n==1 and name=='E2')
     self.assertEqual(('示例 '+name+'（L1）') in text,expected)
     if not expected:
      with self.assertRaises(ValueError):read_file(work,'demo_'+name+'.md')
 def test_private_paths_absent_from_six_full_prompts(self):
  task=load_task('L2_harvey_w0_ki')
  for i in range(1,7):
   text=json.dumps(build(task,f'P{i}')).lower()
   for token in ('evaluator_only','cems','emsr','ground_truth','hidden_tests','reference_outputs'):self.assertNotIn(token,text)
