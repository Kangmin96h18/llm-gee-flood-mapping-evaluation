import json,os,sys,tempfile,unittest
from pathlib import Path
from floodeval.main_simple_dispatch import dispatch
class EnvironmentAllowlist(unittest.TestCase):
 def test_fake_secret_and_other_unlisted_values_absent_in_real_child(self):
  base=Path(__file__).resolve().parents[1]/'evaluator_only/stage2_sealed/longrun_20261028/test_temp';base.mkdir(parents=True,exist_ok=True)
  with tempfile.TemporaryDirectory(dir=base) as folder:
   env=dict(os.environ)
   for key in ('FAKE_SECRET_TOKEN','OPENROUTER_API_KEY','GOOGLE_APPLICATION_CREDENTIALS','AWS_ACCESS_KEY_ID','GH_TOKEN','FLOODEVAL_FAKE_SECRET_TOKEN','UNLISTED_ORDINARY_VALUE','PYTHONPATH'):env[key]='synthetic-sentinel-not-a-real-secret'
   env['FLOODEVAL_DEADLINE']='123';env['NUMBER_OF_PROCESSORS']='2'
   names=['FAKE_SECRET_TOKEN','OPENROUTER_API_KEY','GOOGLE_APPLICATION_CREDENTIALS','AWS_ACCESS_KEY_ID','GH_TOKEN','FLOODEVAL_FAKE_SECRET_TOKEN','UNLISTED_ORDINARY_VALUE','PYTHONPATH']
   code='import os,json; print(json.dumps({"present": [k for k in '+repr(names)+' if k in os.environ], "deadline":os.environ.get("FLOODEVAL_DEADLINE"),"processors":os.environ.get("NUMBER_OF_PROCESSORS"),"temp":os.environ.get("TEMP")}))'
   result=dispatch([sys.executable,'-B','-c',code],cwd=folder,env=env,timeout=20,kind='normal')
   self.assertEqual(result.returncode,0,result.stderr.decode());got=json.loads(result.stdout)
   self.assertEqual(got['present'],[]);self.assertEqual(got['deadline'],'123');self.assertEqual(got['processors'],'2');self.assertEqual(got['temp'],str(Path(folder).resolve()))
