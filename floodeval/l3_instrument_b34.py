"""B34: identified statistical positions only; original numerical checks retained."""
import copy,inspect,math
from floodeval.l3_instrument_v2 import Probe as OriginalProbe, EDGES, shifted, count_shift
from floodeval.b34_types import cd_mapping,restore_return,pack_return

class FrameworkPending(RuntimeError):
    """Unsupported observation schema is a framework question, not model failure."""

METADATA={'tile_id','tileId','id','system:index','geometry','crs','transform','crsTransform','bbox','columns','version','type','tile_pixels'}

class Probe(OriginalProbe):
    def __init__(self,cfg,ev):
        super().__init__(cfg,ev)
        self.omitted_empty_histograms=[]

    def mutate(self,value):
        histograms=[];numbers=[];omitted=[]
        def histogram(v):
            return isinstance(v,list) and len(v)==256 and all(isinstance(p,list) and len(p)==2 and p[0]==EDGES[i] for i,p in enumerate(v))
        def stat(v,path):
            if histogram(v):
                counts=shifted([p[1] for p in v]);histograms.append(counts)
                return [[EDGES[i],n] for i,n in enumerate(counts)]
            if v is None:
                histograms.append([0]*256);numbers.append(0);return None
            if v==[]:
                histograms.append([0]*256);return []
            if isinstance(v,(int,float)) and not isinstance(v,bool):
                changed=v+1 if self.contract=='change_detection' else count_shift(v)
                numbers.append(changed);return changed
            raise FrameworkPending('unrecognized statistical value at '+path)
        def properties(v,path):
            if not isinstance(v,dict):raise FrameworkPending('non-dictionary statistics at '+path)
            out={}
            for k,x in v.items():
                out[k]=copy.deepcopy(x) if k in METADATA else stat(x,path+'/'+k)
            return out
        def wrapper(v,path):
            if isinstance(v,dict):
                if v.get('type')=='FeatureCollection':
                    if not isinstance(v.get('features'),list):raise FrameworkPending('invalid FeatureCollection')
                    if set(v)-{'type','features',*METADATA}:raise FrameworkPending('unknown FeatureCollection fields')
                    # Null histogram properties may be omitted on EE Features.
                    # Recognize the field from real histograms in this collection;
                    # only its paired zero count proves an empty observation.
                    fields={k for f in v['features'] if isinstance(f,dict) and isinstance(f.get('properties'),dict)
                            for k,x in f['properties'].items() if k.endswith('_histogram') and histogram(x)}
                    out=copy.deepcopy(v);out['features']=[feature(x,path+'/features/'+str(i),fields) for i,x in enumerate(v['features'])];return out
                if v.get('type')=='Feature':return feature(v,path)
                # A numeric-key dictionary is an explicit indexed collection.
                if v and all(str(k).isdigit() and isinstance(x,dict) for k,x in v.items()):
                    return {k:wrapper(x,path+'/'+k) for k,x in v.items()}
                # B40: named reduceRegion collections have the same structure
                # as indexed collections; metadata is not an observation.
                values=[x for k,x in v.items() if k not in METADATA]
                if values and all(isinstance(x,dict) for x in values):
                    return {k:copy.deepcopy(x) if k in METADATA else wrapper(x,path+'/'+k) for k,x in v.items()}
                return properties(v,path)
            if isinstance(v,list) and v and not histogram(v):
                # B42a: a histogram column and an explicitly paired count
                # column are the sole exception for bare numbers in lists.
                if (len(v)==2 and all(isinstance(x,list) for x in v) and v[0]
                    and all(x is None or histogram(x) for x in v[0])
                    and all(x is None or isinstance(x,(int,float)) for x in v[1])):
                    if len(v[0])!=len(v[1]):raise FrameworkPending('paired collection length mismatch at '+path)
                    for h,n in zip(v[0],v[1]):
                        try:
                            valid=n is None or (not isinstance(n,bool) and math.isfinite(n) and n>=0)
                            if h is None:valid=valid and (n is None or n==0)
                            else:
                                total=math.fsum(p[1] for p in h)
                                valid=valid and n is not None and math.isfinite(total) and total<=n
                        except (TypeError,ValueError,OverflowError):valid=False
                        if not valid:raise FrameworkPending('invalid histogram/count pair at '+path)
                    hist=[stat(x,path+'/0/'+str(i)) for i,x in enumerate(v[0])]
                    counts=[]
                    for i,n in enumerate(v[1]):
                        if n is None:counts.append(stat(n,path+'/1/'+str(i)))
                        else:
                            changed=count_shift(n);numbers.append(changed);counts.append(changed)
                    return [hist,counts]
                # B42: retain histograms and empty lists as statistical leaves.
                if all(x is None or isinstance(x,(dict,list)) for x in v):
                    return [wrapper(x,path+'/'+str(i)) for i,x in enumerate(v)]
            return stat(v,path)
        def feature(v,path,histogram_fields=()):
            if not isinstance(v,dict) or v.get('type')!='Feature' or set(v)-{'type','properties',*METADATA}:
                raise FrameworkPending('unknown Feature wrapper at '+path)
            props=v.get('properties');out=copy.deepcopy(v);out['properties']=properties(props,path+'/properties')
            for key in histogram_fields:
                count_key=key[:-len('_histogram')]+'_count';count=props.get(count_key)
                if key not in props and isinstance(count,(int,float)) and not isinstance(count,bool) and count==0:
                    histograms.append([0]*256)
                    omitted.append({'path':path+'/properties/'+key,'paired_count_key':count_key,'observed_count':count,'histogram_key_omitted':True})
            return out
        changed=wrapper(value,'root')
        # No partial evidence from a rejected wrapper.
        self.histograms.extend(histograms);self.numbers.extend(numbers)
        self.omitted_empty_histograms.extend(omitted)
        return changed

    def wrap(self,function):
        if self.contract!='change_detection':return super().wrap(function)
        def call(*args,**kwargs):
            saved={}
            def canonical(n,s,s2,k):
                natural=function(n,s,s2,k);saved['natural']=natural;return cd_mapping(natural)
            forced=super(Probe,self).wrap(canonical)(*args,**kwargs)
            natural=saved['natural'];restored=restore_return(natural,forced)
            self.calls[-1].update(natural_return_type=pack_return(natural)['kind'],injected_return_type=pack_return(restored)['kind'])
            return restored
        return call
