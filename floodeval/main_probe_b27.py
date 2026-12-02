"""Bounded read-only probe worker; explicit AST allowlist, no general file/API tools."""
import ast,json,math,subprocess,sys,time,shutil
from pathlib import Path
ATTRS=set('Image ImageCollection Geometry Reducer Filter Number List Dictionary Date Projection Algorithms Rectangle Point Polygon constant cat select rename bandNames projection crs transform nominalScale getInfo get size first filter filterDate filterBounds eq neq lt lte gt gte And Or Not add subtract multiply divide pow sqrt abs log exp updateMask mask unmask clip reproject setDefaultProjection reduceRegion reduceRegions reduce histogram fixedHistogram sum count min max mean stdDev combine unweighted sample sampleRectangle arrayCat arraySlice arrayProject arrayFlatten toDouble toFloat toInt toUint8 addBands normalizedDifference metadata propertyNames toDictionary aggregate_array aggregate_histogram distinct sort limit mosaic median map merge iterate format parse sequence repeat zip enumerate slice contains values keys date difference advance millis round floor ceil sin cos pi'.split())
SAFE_BUILTINS={'print':print,'len':len,'int':int,'float':float,'str':str,'bool':bool,'range':range,'sum':sum,'min':min,'max':max,'abs':abs,'list':list,'dict':dict,'tuple':tuple,'enumerate':enumerate,'zip':zip}
# B27: exactly the approved additions; no removal from the original mapping.
SAFE_BUILTINS.update({name:value for name,value in [
 ('isinstance',isinstance),('sorted',sorted),('reversed',reversed),('round',round),
 ('any',any),('all',all),('set',set),('map',map),('filter',filter),
 ('divmod',divmod),('pow',pow),('repr',repr),('Exception',Exception),
 ('ValueError',ValueError),('TypeError',TypeError),('KeyError',KeyError),
 ('IndexError',IndexError),('ZeroDivisionError',ZeroDivisionError)]})
def builtin_error(name):
 return f'probe builtin not allowed: {name}; allowed builtins: {sorted(SAFE_BUILTINS)}'

def execute_source(code,scope,filename,*,importer=None):
 tree=validate(code)
 allowed=dict(SAFE_BUILTINS)
 if importer is not None:allowed['__import__']=importer
 scope['__builtins__']=allowed
 try:exec(compile(tree,filename,'exec'),scope,scope)
 except NameError as exc:
  tb=exc.__traceback__
  while tb.tb_next is not None:tb=tb.tb_next
  if tb.tb_frame.f_code.co_filename==filename:raise ValueError(builtin_error(exc.name)) from None
  raise
 return scope

def validate(code):
 tree=ast.parse(code)
 for n in ast.walk(tree):
  if isinstance(n,(ast.Import,ast.ImportFrom)):
   names=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module]
   if any(x not in ('ee','math','json') for x in names) or isinstance(n,ast.ImportFrom):raise ValueError('only import ee, math, json is allowed')
  if isinstance(n,ast.Attribute) and n.attr not in ATTRS|{'dumps','loads','isfinite'}:raise ValueError('probe attribute not allowed: '+n.attr)
  if isinstance(n,ast.Name) and (n.id.startswith('_') or n.id in {'open','exec','eval','compile','getattr','setattr','delattr','globals','locals','vars','type','object','help','input','breakpoint','__import__','hasattr'}):raise ValueError(builtin_error(n.id))
  if isinstance(n,(ast.With,ast.AsyncWith,ast.ClassDef,ast.AsyncFunctionDef,ast.Global,ast.Nonlocal)):raise ValueError('probe statement not allowed')
 return tree
def execute_probe(code,work,python,timeout,*,before_gee_run,env=None,windows=None):
 from floodeval.main_probe_v3 import execute_probe as simple_probe
 return simple_probe(code,work,python,timeout,before_gee_run=before_gee_run,env=env,windows=windows)

def worker(source):
 import ee,os
 if 'FLOODEVAL_IDENTITY_CONFIG' in os.environ:
  sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
  from floodeval.main_identity import install_ee_identity
  install_ee_identity(ee,json.loads(os.environ.pop('FLOODEVAL_IDENTITY_CONFIG')))
 code=Path(source).read_text(encoding='utf-8');tree=validate(code)
 ee.Initialize(project='YOUR_EE_PROJECT')
 def importer(name,*args):
  if name not in ('ee','math','json'):raise ImportError('probe import denied')
  return {'ee':ee,'math':math,'json':json}[name]
 scope={'ee':ee,'math':math,'json':json}
 execute_source(code,scope,str(source),importer=importer)
if __name__=='__main__':worker(sys.argv[1])
