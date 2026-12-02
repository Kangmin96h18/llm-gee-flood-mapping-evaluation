"""Bounded read-only probe worker; explicit AST allowlist, no general file/API tools."""
import ast,json,math,subprocess,sys,time,shutil
from pathlib import Path
ATTRS=set('Image ImageCollection Geometry Reducer Filter Number List Dictionary Date Projection Algorithms Rectangle Point Polygon constant cat select rename bandNames projection crs transform nominalScale getInfo get size first filter filterDate filterBounds eq neq lt lte gt gte And Or Not add subtract multiply divide pow sqrt abs log exp updateMask mask unmask clip reproject setDefaultProjection reduceRegion reduceRegions reduce histogram fixedHistogram sum count min max mean stdDev combine unweighted sample sampleRectangle arrayCat arraySlice arrayProject arrayFlatten toDouble toFloat toInt toUint8 addBands normalizedDifference metadata propertyNames toDictionary aggregate_array aggregate_histogram distinct sort limit mosaic median map merge iterate format parse sequence repeat zip enumerate slice contains values keys date difference advance millis round floor ceil sin cos pi'.split())
SAFE_BUILTINS={'print':print,'len':len,'int':int,'float':float,'str':str,'bool':bool,'range':range,'sum':sum,'min':min,'max':max,'abs':abs,'list':list,'dict':dict,'tuple':tuple,'enumerate':enumerate,'zip':zip}
def validate(code):
 tree=ast.parse(code)
 for n in ast.walk(tree):
  if isinstance(n,(ast.Import,ast.ImportFrom)):
   names=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module]
   if any(x not in ('ee','math','json') for x in names) or isinstance(n,ast.ImportFrom):raise ValueError('only import ee, math, json is allowed')
  if isinstance(n,ast.Attribute) and n.attr not in ATTRS|{'dumps','loads','isfinite'}:raise ValueError('probe attribute not allowed: '+n.attr)
  if isinstance(n,ast.Name) and (n.id.startswith('_') or n.id in {'open','exec','eval','compile','getattr','setattr','delattr','globals','locals','vars','type','object','help','input','breakpoint','__import__'}):raise ValueError('probe name not allowed')
  if isinstance(n,(ast.With,ast.AsyncWith,ast.ClassDef,ast.AsyncFunctionDef,ast.Global,ast.Nonlocal)):raise ValueError('probe statement not allowed')
 return tree
def execute_probe(code,work,python,timeout,*,before_gee_run,env=None,windows=None):
 from floodeval.main_probe_v2 import execute_probe as simple_probe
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
 scope={'__builtins__':dict(SAFE_BUILTINS,__import__=importer),'ee':ee,'math':math,'json':json}
 exec(compile(tree,str(source),'exec'),scope,scope)
if __name__=='__main__':worker(sys.argv[1])
