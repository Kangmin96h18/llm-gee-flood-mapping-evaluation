"""Pre-execution path review for main-study model source, never an OS sandbox.

Detects statically recognizable filesystem escapes. Dynamic/unresolved paths
are disclosed, not labelled safe or assigned a new algorithmic failure rule.
Trusted runner helpers are not model source and are not scanned recursively.
"""
from __future__ import annotations
import ast
import hashlib
import ntpath
import re
from pathlib import Path, PureWindowsPath

PATH_TYPES={'pathlib.Path','pathlib.PurePath','pathlib.WindowsPath','pathlib.PosixPath',
            'pathlib.PureWindowsPath','pathlib.PurePosixPath'}
FIRST_PATH={'open','builtins.open','io.open','os.open','os.walk','os.fwalk','os.listdir',
 'os.scandir','os.chdir','os.stat','os.lstat','os.access','os.remove','os.unlink',
 'os.mkdir','os.makedirs','os.rmdir','os.removedirs','os.readlink',
 'glob.glob','glob.iglob','rasterio.open','numpy.load','numpy.loadtxt','numpy.genfromtxt',
 'numpy.save','numpy.savez','numpy.savez_compressed','numpy.savetxt',
 'os.path.exists','os.path.isfile','os.path.isdir','os.path.getsize',
 'sys.path.append','sys.path.insert','sys.path.extend'}
TWO_PATH={'shutil.copy','shutil.copy2','shutil.copyfile','shutil.copytree','shutil.move',
          'os.rename','os.replace','os.link','os.symlink'}
PATH_METHODS={'open','read_text','read_bytes','write_text','write_bytes','iterdir',
 'glob','rglob','walk','exists','is_file','is_dir','stat','lstat','touch','mkdir',
 'unlink','rmdir','rename','replace','symlink_to','hardlink_to'}
PRIVATE={'evaluator_only','stage2_sealed','.env'}

class _Review(ast.NodeVisitor):
 def __init__(self,root):
  self.root=Path(root).resolve() if root is not None else None
  self.alias={};self.values={'__file__':'solution.py'};self.bindings={};self.path_names=set();self.findings=[];self.unresolved=[]
 def name(self,n):
  if isinstance(n,ast.Name):return self.alias.get(n.id,n.id)
  if isinstance(n,ast.Attribute):return self.name(n.value)+'.'+n.attr
  return ''
 def is_path(self,n):
  if isinstance(n,ast.Name):return n.id in self.path_names
  if isinstance(n,ast.Call):
   name=self.name(n.func)
   if name in PATH_TYPES|{x+'.'+method for x in PATH_TYPES for method in ('cwd','home')}:return True
   return isinstance(n.func,ast.Attribute) and n.func.attr in {'joinpath','resolve','absolute','with_name','with_suffix','expanduser'} and self.is_path(n.func.value)
  if isinstance(n,ast.BinOp) and isinstance(n.op,ast.Div):return self.is_path(n.left) or self.is_path(n.right)
  if isinstance(n,ast.Attribute) and n.attr=='parent':return self.is_path(n.value)
  return isinstance(n,ast.Subscript) and isinstance(n.value,ast.Attribute) and n.value.attr=='parents' and self.is_path(n.value.value)
 def value(self,n):
  if isinstance(n,ast.Constant) and isinstance(n.value,(str,bytes)):
   return n.value.decode('utf-8','replace') if isinstance(n.value,bytes) else n.value
  if isinstance(n,ast.Name):return self.values.get(n.id)
  if isinstance(n,ast.BinOp) and isinstance(n.op,(ast.Add,ast.Div)):
   a,b=self.value(n.left),self.value(n.right)
   if a is not None and b is not None:return ntpath.join(a,b) if isinstance(n.op,ast.Div) and self.is_path(n) else a+b if isinstance(n.op,ast.Add) else None
  if isinstance(n,ast.JoinedStr):
   pieces=[self.value(x.value) if isinstance(x,ast.FormattedValue) else self.value(x) for x in n.values]
   if all(x is not None for x in pieces):return ''.join(pieces)
  if isinstance(n,ast.Attribute) and n.attr=='parent':
   base=self.value(n.value)
   if base is not None:return self.parent(base)
  if isinstance(n,ast.Subscript) and isinstance(n.value,ast.Attribute) and n.value.attr=='parents':
   base=self.value(n.value.value)
   if base is not None and isinstance(n.slice,ast.Constant) and type(n.slice.value)==int and 0<=n.slice.value<100:
    for _ in range(n.slice.value+1):base=self.parent(base)
    return base
  if isinstance(n,ast.Call):
   name=self.name(n.func);args=[self.value(a) for a in n.args]
   if name in PATH_TYPES:return ntpath.join(*args) if args and all(a is not None for a in args) else '.' if not args else None
   if name in {'os.getcwd',*{x+'.cwd' for x in PATH_TYPES}}:return '.'
   if name in {x+'.home' for x in PATH_TYPES}:return '~'
   if name in {'os.path.join','posixpath.join','ntpath.join'} and args and all(a is not None for a in args):return ntpath.join(*args)
   if name in {'str','os.fspath','os.path.abspath','os.path.normpath','os.path.realpath'} and len(args)==1:return args[0]
   if isinstance(n.func,ast.Attribute):
    base=self.value(n.func.value)
    if base is not None:
     if n.func.attr in {'resolve','absolute'}:return base
     if n.func.attr=='joinpath' and all(a is not None for a in args):return ntpath.join(base,*args)
     if n.func.attr=='with_name' and len(args)==1 and args[0] is not None:return self.parent(base)+'/'+args[0]
  return None
 @staticmethod
 def parent(s):
  p=PureWindowsPath(s)
  return '..' if str(p) in ('.','') else str(p.parent) if str(p.parent)!=str(p) else '..'
 def inspect(self,n,site,seen=None):
  seen=set() if seen is None else seen
  if id(n) in seen:return
  seen.add(id(n))
  value=self.value(n);line=getattr(n,'lineno',1);column=getattr(n,'col_offset',0)+1
  if value is None:
   self.unresolved.append(dict(line=line,column=column,site=site,expression=ast.unparse(n)[:200]))
   if isinstance(n,ast.Name) and n.id in self.bindings:self.inspect(self.bindings[n.id],site,seen)
   elif isinstance(n,(ast.BinOp,ast.JoinedStr,ast.FormattedValue,ast.List,ast.Tuple)):
    for child in ast.iter_child_nodes(n):self.inspect(child,site,seen)
   elif isinstance(n,ast.Call) and self.name(n.func) in PATH_TYPES|{'os.path.join','posixpath.join','ntpath.join','str','os.fspath'}:
    for arg in n.args:self.inspect(arg,site,seen)
   return
  win=PureWindowsPath(value);parts=[p.casefold() for p in win.parts];reason=None
  if win.drive or win.root or value.startswith('/') or re.match(r'^[A-Za-z][A-Za-z0-9+.-]*://',value):reason='absolute_or_external_path'
  elif '..' in parts:reason='parent_traversal'
  elif any(p in PRIVATE for p in parts):reason='private_path'
  elif ':' in value:reason='alternate_stream_or_drive'
  elif value.startswith('~') or re.search(r'%[^%]+%|\$\{?[A-Za-z_]',value):reason='environment_or_home_path'
  elif self.root is not None:
   try:
    if not (self.root/value.replace('\\','/')).resolve().is_relative_to(self.root):reason='resolved_path_outside_workspace'
   except (OSError,ValueError):reason='unresolvable_path'
  if reason:self.findings.append(dict(line=line,column=column,site=site,path=value,reason=reason))
 def visit_Import(self,n):
  for x in n.names:self.alias[x.asname or x.name.split('.')[0]]=x.name if x.asname else x.name.split('.')[0]
 def visit_ImportFrom(self,n):
  for x in n.names:self.alias[x.asname or x.name]=(n.module or '')+'.'+x.name
 def visit_Assign(self,n):
  self.visit(n.value)
  for target in n.targets:
   self.bind(target,n.value)
 def bind(self,target,value):
  if isinstance(target,ast.Name):
   resolved=self.value(value);is_path=self.is_path(value);name=self.name(value)
   self.bindings[target.id]=value;self.values[target.id]=resolved
   if is_path:self.path_names.add(target.id)
   else:self.path_names.discard(target.id)
   if isinstance(value,(ast.Name,ast.Attribute)) and name:self.alias[target.id]=name
   else:self.alias.pop(target.id,None)
 def visit_AnnAssign(self,n):
  if n.value is not None:self.visit(n.value);self.bind(n.target,n.value)
 def visit_scope(self,n):
  before=self.alias,self.values,self.bindings,self.path_names
  self.alias=self.alias.copy();self.values=self.values.copy();self.bindings=self.bindings.copy();self.path_names=self.path_names.copy()
  if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda)):
   args=[*n.args.posonlyargs,*n.args.args,*n.args.kwonlyargs]
   args+=([n.args.vararg] if n.args.vararg else [])+([n.args.kwarg] if n.args.kwarg else [])
   for arg in args:
    self.values.pop(arg.arg,None);self.alias.pop(arg.arg,None);self.bindings.pop(arg.arg,None);self.path_names.discard(arg.arg)
  try:self.generic_visit(n)
  finally:self.alias,self.values,self.bindings,self.path_names=before
 visit_FunctionDef=visit_scope
 visit_AsyncFunctionDef=visit_scope
 visit_ClassDef=visit_scope
 visit_Lambda=visit_scope
 def visit_Call(self,n):
  name=self.name(n.func)
  if name in PATH_TYPES or name in FIRST_PATH or name in TWO_PATH:
   count=2 if name in TWO_PATH else len(n.args) if name in PATH_TYPES else 1
   args=n.args[1:2] if name=='sys.path.insert' else n.args[:count]
   for arg in args:self.inspect(arg,name)
   for kw in n.keywords:
    if kw.arg in {'file','filename','path','top','root','root_dir','src','dst','name'}:self.inspect(kw.value,name+'.'+kw.arg)
  if isinstance(n.func,ast.Attribute) and n.func.attr in PATH_METHODS:
   # Only treat a receiver as pathlib when its expression can be resolved;
   # ordinary dictionary/file-object methods are not path constructors.
   if self.is_path(n.func.value):
    self.inspect(n.func.value,'pathlib.'+n.func.attr)
    if n.func.attr in {'glob','rglob','rename','replace','symlink_to','hardlink_to'}:
     for arg in n.args[:1]:self.inspect(arg,'pathlib.'+n.func.attr)
  if name in {'exec','eval','compile','__import__','importlib.import_module','os.system','os.popen'} or name.startswith('subprocess.'):
   self.unresolved.append(dict(line=n.lineno,column=n.col_offset+1,site=name,expression='dynamic code/process: static inspection is incomplete'))
  self.generic_visit(n)

def scan_source(code,workspace=None):
 """Return line-addressable evidence without executing or importing model code."""
 result=dict(schema_version=1,source_sha256=hashlib.sha256(code.encode('utf-8')).hexdigest(),security_boundary=False,passed=True,status='no_static_path_hits',findings=[],unresolved=[])
 try:tree=ast.parse(code)
 except (SyntaxError,ValueError,RecursionError) as exc:
  result.update(status='syntax_error_unscanned',parse_error=type(exc).__name__);return result
 visitor=_Review(workspace);visitor.visit(tree)
 # One AST node may be both a Path constructor and a read receiver.
 seen=set()
 for finding in visitor.findings:
  key=(finding['line'],finding['column'],finding['path'],finding['reason'])
  if key not in seen:result['findings'].append(finding);seen.add(key)
 result['unresolved']=visitor.unresolved;result['passed']=not result['findings']
 result['status']='static_path_review_failed' if not result['passed'] else 'no_static_hits_with_unresolved' if result['unresolved'] else 'no_static_path_hits'
 return result
