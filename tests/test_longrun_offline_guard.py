import json,subprocess,sys,tempfile,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class OfflineNetworkGuardTests(unittest.TestCase):
 def test_provider_request_and_dotenv_are_blocked_before_io(self):
  base=ROOT/'evaluator_only/stage2_sealed/longrun_20261028/test_temp';base.mkdir(parents=True,exist_ok=True)
  with tempfile.TemporaryDirectory(dir=base) as d:
   script="from floodeval.dryrun_guard import install_network_guard\nimport urllib.request,json,pathlib\ninstall_network_guard("+repr(str(Path(d)/'network.jsonl'))+")\nblocked=[]\nfor name,fn in [('provider',lambda:urllib.request.urlopen('https://openrouter.ai/api/v1/chat/completions')),('dotenv',lambda:open('.env'))]:\n try:fn()\n except PermissionError:blocked.append(name)\nprint(json.dumps(blocked))\n"
   proc=subprocess.run([sys.executable,'-B','-c',script],cwd=ROOT,capture_output=True,timeout=30)
   self.assertEqual(proc.returncode,0,proc.stderr.decode());self.assertEqual(json.loads(proc.stdout),['provider','dotenv'])
 def test_constructor_guard_rejects_attempt_before_real_initialization(self):
  from floodeval.dryrun_guard import ProviderConstructionGuard
  from floodeval.main_client import OpenRouterToolsClient
  with ProviderConstructionGuard() as guard:
   self.assertEqual(guard.attempts,0)
   with self.assertRaises(PermissionError):OpenRouterToolsClient.__init__(object(),None)
   self.assertEqual(guard.attempts,1)
