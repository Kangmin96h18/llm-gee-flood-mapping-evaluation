import numpy as np, rasterio, json, sys, math
from pathlib import Path
import os
base = str(Path(os.environ.get("FLOOD_WINDOW_ROOT", "evaluator_only/s24_windows")) / "%s")
def run(win, ks):
    b=base%win
    pre=rasterio.open(b+'/inputs/run_12_vv/pre_VV_float64.tif').read(1)
    post=rasterio.open(b+'/inputs/run_12_vv/post_VV_float64.tif').read(1)
    z=np.load(b+'/inputs/run_09/input_domains.npz')
    county=z['county']; perm=z['permanent']; known=z['jrc_known']; prev=z['pre_valid']; postv=z['post_valid']
    truth=rasterio.open(b+'/gt/EMSR229_01HOUSTON_01DELINEATION_MONIT01_v1/labels.tif').read(1)
    valid=county&prev&postv&np.isfinite(pre)&np.isfinite(post)
    d=np.where(valid,post-pre,np.nan)
    n=int(valid.sum()); s=float(np.nansum(d)); s2=float(np.nansum(d*d))
    mean=s/n; std=math.sqrt(s2/n-mean*mean)
    print(win,'n',n,'mean',mean,'std',std)
    dom_full=county&np.isin(truth,(0,1))
    dom=dom_full&~perm
    print(' domain full',int(dom_full.sum()),'flood',int((dom_full&(truth==1)).sum()),'| no-perm',int(dom.sum()),'flood',int((dom&(truth==1)).sum()))
    rows=[]
    for k in ks:
        thr=mean-k*std
        flood=valid&(d<thr)&~perm
        classified=valid&known
        out=[]
        for D in (dom,dom_full):
            cl=D&classified
            tp=int((cl&flood&(truth==1)).sum()); fp=int((cl&flood&(truth==0)).sum())
            fn=int((cl&~flood&(truth==1)).sum()); u1=int((D&~classified&(truth==1)).sum())
            p=tp/(tp+fp) if tp+fp else float('nan'); r=tp/(tp+fn) if tp+fn else float('nan')
            f1=2*tp/(2*tp+fp+fn+u1) if tp else 0.0; iou=tp/(tp+fp+fn+u1) if tp else 0.0
            ar=(tp+fp)/int((D&(truth==1)).sum())
            out.append(dict(tp=tp,fp=fp,fn=fn,u1=u1,p=p,r=r,f1=f1,iou=iou,ar=ar))
        rows.append(dict(k=k,thr=thr,noperm=out[0],full=out[1]))
        o=out[0]; print(f" k={k:.2f} thr={thr:7.3f} P={o['p']:.3f} R={o['r']:.3f} F1={o['f1']:.3f} IoU={o['iou']:.3f} area={o['ar']:.2f} | full F1={out[1]['f1']:.3f}")
    return dict(window=win,n=n,mean=mean,std=std,rows=rows)
ks=[0.5,0.75,1.0,1.25,1.5,1.6,1.65,1.7,1.75,1.8,1.85,1.9,2.0,2.05,2.1,2.15,2.2,2.25,2.5,2.75,3.0,3.5,4.0]
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Recalculate the registered CD sensitivity experiment.")
    parser.add_argument("windows", nargs="+")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = [run(window, ks) for window in args.windows]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=1)
