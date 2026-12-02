"""B21 static review. No execution; unresolved ordinary paths go to audit guard."""
import ast,hashlib
from floodeval.main_path_check import _Review,PATH_TYPES

ENUM={'os.walk','os.fwalk','os.listdir','os.scandir','glob.glob','glob.iglob'}
PROCESS={'os.system','os.popen','os.startfile','os.fork','os.forkpty','os.posix_spawn','os.posix_spawnp'}
class Review(_Review):
 def value(self,n):
  if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute):
   base=super().value(n.func.value)
   if base is not None and n.func.attr=='format':
    values=[self.value(a) for a in n.args]
    if all(v is not None for v in values) and not n.keywords:
     try:return base.format(*values)
     except (IndexError,KeyError,ValueError):pass
   if base is not None and n.func.attr=='join' and len(n.args)==1 and isinstance(n.args[0],(ast.List,ast.Tuple)):
    values=[self.value(a) for a in n.args[0].elts]
    if all(v is not None for v in values):return base.join(values)
  return super().value(n)
 def finding(self,n,name,reason):
  self.findings.append(dict(line=n.lineno,column=n.col_offset+1,site=name,path=ast.unparse(n)[:200],reason=reason))
 def visit_Call(self,n):
  name=self.name(n.func)
  if name in PROCESS or name.startswith(('subprocess.','os.spawn','os.exec')):
   self.finding(n,name,'external_process_forbidden')
  if name in {'os.link','os.symlink'} or (isinstance(n.func,ast.Attribute) and n.func.attr in {'symlink_to','hardlink_to'} and self.is_path(n.func.value)):
   self.finding(n,name,'filesystem_link_creation_forbidden')
  if name in ENUM:
   roots=n.args[:1]+[k.value for k in n.keywords if k.arg in {'path','top','root_dir','pathname'}]
   if any(self.value(x) is None for x in roots):self.finding(n,name,'unresolved_enumeration_root')
  if isinstance(n.func,ast.Attribute) and n.func.attr in {'iterdir','glob','rglob','walk'} and self.is_path(n.func.value):
   if self.value(n.func.value) is None:self.finding(n,'pathlib.'+n.func.attr,'unresolved_enumeration_root')
  super().visit_Call(n)

def scan_source(code,workspace=None):
 result=dict(schema_version=2,source_sha256=hashlib.sha256(code.encode()).hexdigest(),security_boundary=False,passed=True,status='no_static_path_hits',findings=[],unresolved=[])
 try:tree=ast.parse(code)
 except (SyntaxError,ValueError,RecursionError) as exc:
  result.update(status='syntax_error_unscanned',parse_error=type(exc).__name__);return result
 visitor=Review(workspace);visitor.visit(tree);seen=set()
 for f in visitor.findings:
  key=(f['line'],f['column'],f['path'],f['reason'])
  if key not in seen:result['findings'].append(f);seen.add(key)
 result['unresolved']=visitor.unresolved;result['passed']=not result['findings']
 result['status']='static_path_review_failed' if not result['passed'] else 'no_static_hits_with_unresolved' if result['unresolved'] else 'no_static_path_hits'
 return result
