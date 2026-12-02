"""Public main-study prompt composition, separate from pilot templates."""
import json,shutil,re
from pathlib import Path
from floodeval.tasks import ROOT
from floodeval.main_run import BUDGET,TOOLS
TEMPLATES=ROOT/'prompts/main_20261027'
PROHIBITED=re.compile(r'CEMS|EMSR|ground[ _-]?truth|evaluator_only|stage2_sealed|reference_outputs|hidden_tests|input_domains',re.I)
def prepare_workspace(task,condition,directory):
 """Expose only this condition's examples, never the entire task packet."""
 cfg=json.loads((TEMPLATES/(condition+'.json')).read_text(encoding='utf-8'))
 build(task,condition)  # Fail before exposing any files if the packet violates B13.
 directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
 names=[task.meta['card']]
 names+=[] if cfg['examples']==0 else [task.meta['demo']] if cfg['examples']==1 else task.meta['demo_three']
 for name in names:shutil.copyfile(task.directory/name,directory/Path(name).name)
 public=task.directory/'public'
 if public.exists():
  for p in public.iterdir():
   if not p.is_file():raise ValueError('public inputs must be files')
   shutil.copyfile(p,directory/p.name)
 return directory
def build(task,condition):
 cfg=json.loads((TEMPLATES/(condition+'.json')).read_text(encoding='utf-8'))
 system=(TEMPLATES/'system.txt').read_text(encoding='utf-8')+'\n'+cfg['instruction']
 user=task.card
 public=task.directory/'public'
 if public.exists():
  for p in sorted(public.iterdir()):
   if p.is_file() and p.suffix in ('.json','.py','.txt','.md'):user+='\n\n## Supplied file: '+p.name+'\n```'+('python' if p.suffix=='.py' else 'json' if p.suffix=='.json' else 'text')+'\n'+p.read_text(encoding='utf-8')+'\n```'
 names=[] if cfg['examples']==0 else [task.meta['demo']] if cfg['examples']==1 else task.meta['demo_three']
 for name in names:
  p=(task.directory/name).resolve()
  if not p.is_relative_to(task.directory.resolve()):raise ValueError('demo path escapes packet')
  user+='\n\n'+p.read_text(encoding='utf-8')
 if PROHIBITED.search(system+'\n'+user):raise ValueError('BLOCKED_B13: model-visible packet contains prohibited truth/private material; preserve source and request reviewed replacement')
 return {'condition':condition,'mode':cfg['mode'],'messages':[{'role':'system','content':system},{'role':'user','content':user}],'tools':TOOLS if cfg['mode']=='react' else None,'budget':BUDGET}
