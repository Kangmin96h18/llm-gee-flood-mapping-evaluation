import os,tempfile,unittest,types
from pathlib import Path
from unittest.mock import patch
from floodeval.main_identity import config_from_env,child_env,install_ee_identity,run_program
class DummyEE:
 def __init__(self):self.calls=[]
 def ServiceAccountCredentials(self,email,key_file,scopes=None):return ('service',email,key_file)
 def Initialize(self,*args,**kw):self.calls.append((args,kw))
class IdentityTests(unittest.TestCase):
 def test_default_is_explicit_D1(self):self.assertEqual(config_from_env({})['deviation'],'D1')
 def test_partial_config_fails_closed(self):
  with self.assertRaises(ValueError):config_from_env({'FLOODEVAL_GEE_KEY_FILE':'missing'})
 def test_env_does_not_pass_model_api_keys(self):
  env=child_env({'mode':'personal','deviation':'D1'},environ={'PATH':'x','OPENROUTER_API_KEY':'secret','GOOGLE_APPLICATION_CREDENTIALS':'admin.json'})
  self.assertNotIn('OPENROUTER_API_KEY',env);self.assertNotIn('GOOGLE_APPLICATION_CREDENTIALS',env)
 def test_service_identity_forced_even_when_helper_initializes_again(self):
  ee=DummyEE();config={'mode':'service_account','email':'reader@example','key_file':'key.json','project':'YOUR_EE_PROJECT'}
  install_ee_identity(ee,config);ee.Initialize(project='YOUR_EE_PROJECT');self.assertEqual(ee.calls[-1][1]['credentials'][0],'service')
  with self.assertRaises(ValueError):ee.Initialize(project='other')
 def test_service_failure_does_not_fallback(self):
  ee=DummyEE();ee.ServiceAccountCredentials=lambda *a,**k:(_ for _ in ()).throw(ValueError('bad key'))
  with self.assertRaises(ValueError):install_ee_identity(ee,{'mode':'service_account','email':'x','key_file':'x','project':'YOUR_EE_PROJECT'})
  self.assertEqual(ee.calls,[])
 def test_key_email_mismatch_fails_closed(self):
  ee=DummyEE();ee.ServiceAccountCredentials=lambda *a,**k:types.SimpleNamespace(service_account_email='wrong@example')
  with self.assertRaises(ValueError):install_ee_identity(ee,{'mode':'service_account','email':'expected@example','key_file':'x','project':'YOUR_EE_PROJECT'})
  self.assertEqual(ee.calls,[])
 def test_real_local_child_no_gee_api(self):
  root=Path(__file__).resolve().parents[1]/'evaluator_only/_tmp_longrun_20261027';root.mkdir(exist_ok=True)
  with tempfile.TemporaryDirectory(dir=root) as tmp:
   with patch.dict(os.environ,{'OPENROUTER_API_KEY':'fixture','TEMP':str(root),'TMP':str(root)}):
    result=run_program("import os,json\nfrom pathlib import Path\nassert 'OPENROUTER_API_KEY' not in os.environ\nPath('result.json').write_text(json.dumps({'ok':True}))\n",Path(tmp),identity={'mode':'personal','deviation':'D1','project':'YOUR_EE_PROJECT'},timeout_s=10)
   self.assertTrue(result.ok,result.stderr_tail);self.assertTrue((Path(tmp)/'identity.json').exists())
