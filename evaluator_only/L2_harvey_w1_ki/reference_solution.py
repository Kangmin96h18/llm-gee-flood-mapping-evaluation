"""Reference A (NumPy, cumulative/vectorised). Valid solution.py for L1_kittler.

Kept outside every model-visible directory. Used as a positive control and to
compute expected values for the hidden fixtures (cross-checked by reference B).
"""

import json
import math
from pathlib import Path

import numpy as np

TIE = 1e-12


def fail(status):
    return {"status": status, "split_index": None, "threshold": None, "criterion": None}


def valid_input(data):
    if not isinstance(data, dict):
        return False
    edges, counts = data.get("bin_edges"), data.get("counts")
    if not isinstance(edges, list) or not isinstance(counts, list):
        return False
    if len(counts) < 1 or len(edges) != len(counts) + 1:
        return False
    for v in edges + counts:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
    if any(b <= a for a, b in zip(edges, edges[1:])) or any(c < 0 for c in counts):
        return False
    return True


def kittler_split(counts, bin_edges, threshold_range):
    edges = bin_edges
    e = np.asarray(edges, dtype=float)
    c = np.asarray(counts, dtype=float)
    x = (e[:-1] + e[1:]) / 2
    total = c.sum()
    B = len(c)
    if B < 2 or total <= 0:
        return fail("NO_VALID_SPLIT")
    positive = np.cumsum(c > 0)
    n0 = np.cumsum(c)[:-1]
    n1 = total - n0
    occupied0 = positive[:-1]
    occupied1 = positive[-1] - occupied0
    J = np.full(B - 1, np.inf)
    for s in range(B - 1):
        if not threshold_range[0] <= e[s + 1] <= threshold_range[1]:
            continue
        if n0[s] <= 0 or n1[s] <= 0 or occupied0[s] < 2 or occupied1[s] < 2:
            continue
        c0, x0, c1, x1 = c[: s + 1], x[: s + 1], c[s + 1 :], x[s + 1 :]
        m0, m1 = (c0 * x0).sum() / n0[s], (c1 * x1).sum() / n1[s]
        v0 = (c0 * (x0 - m0) ** 2).sum() / n0[s]
        v1 = (c1 * (x1 - m1) ** 2).sum() / n1[s]
        P0, P1 = n0[s] / total, n1[s] / total
        J[s] = 1 + 2 * (P0 * np.log(np.sqrt(v0)) + P1 * np.log(np.sqrt(v1))) - 2 * (
            P0 * np.log(P0) + P1 * np.log(P1)
        )
    if not np.isfinite(J).any():
        return fail("NO_VALID_SPLIT")
    j_min = J[np.isfinite(J)].min()
    s = int(np.flatnonzero(J <= j_min + TIE)[0])
    return {"status": "OK", "split_index": s, "threshold": float(e[s + 1]), "criterion": float(J[s])}


def solve(data):
    if not valid_input(data):
        return fail("INVALID_INPUT")
    return kittler(data["bin_edges"], data["counts"])



def main():
    import ee
    from runner_io_main import get_inputs, save_raster
    task=json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs=get_inputs();county=inputs["county_mask"]
    tr=task["window_transform"];width=task["width"];height=task["height"]
    def rectangle(row,col,w,h):
        x=tr[2]+col*tr[0];y=tr[5]+row*tr[4]
        return ee.Geometry.Rectangle([x,y+h*tr[4],x+w*tr[0],y],proj=ee.Projection(task["crs"]),geodesic=False)
    def reduce(image,reducer,region):
        return image.reduceRegion(reducer=reducer,geometry=region,crs=task["crs"],crsTransform=tr,maxPixels=task["max_pixels"],tileScale=task["tile_scale"],bestEffort=False)
    def counts(raw):
        if not raw:return [0]*256
        if len(raw)!=256:raise ValueError("malformed histogram")
        out=[]
        for i,pair in enumerate(raw):
            if len(pair)!=2 or pair[0]!=-40+i*50/256 or pair[1]!=int(pair[1]) or pair[1]<0:raise ValueError("malformed histogram bin")
            out.append(int(pair[1]))
        return out
    edges=[-40+i*50/256 for i in range(257)]
    images={date:ee.Image(task[date+"_id"]).select("VV") for date in ("pre","post")}
    wc=inputs["jrc_waterclass"];obs=inputs["jrc_valid_obs"]
    known=wc.gte(1).And(wc.lte(3)).unmask(0).Or(wc.mask().eq(0).And(obs.unmask(0).gt(0)))
    permanent=wc.eq(3).unmask(0)
    region=rectangle(0,0,width,height)
    if task["contract"]=="change_detection":
        d=images["post"].toDouble().subtract(images["pre"].toDouble()).updateMask(county)
        stats=reduce(ee.Image.cat([d.rename("sum_d"),d.multiply(d).rename("sum_d2"),d.multiply(0).add(1).rename("n")]),ee.Reducer.sum().unweighted(),region).getInfo()
        n=int(stats.get("n") or 0);s=stats.get("sum_d") or 0;s2=stats.get("sum_d2") or 0
        value=cd_threshold(n,s,s2,task["k"])
        result=dict(value,n=n,sum_d=s,sum_d2=s2,outputs={})
        flood=d.lt(value["threshold"]).And(permanent.Not()).updateMask(known) if n else ee.Image(0).updateMask(0)
        result["outputs"]["flood"]=save_raster(flood,"flood")
    else:
        result=dict(status="OK",outputs={});water={}
        if task["contract"]=="kittler_main":result["task_id"]=task["task_id"]
        for date,image in images.items():
            image=image.updateMask(county)
            if task["contract"]=="kittler_main":
                hist=counts(reduce(image,ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),region).get("VV").getInfo())
                value=kittler_split(hist,edges,task["threshold_range"])
                result[date]=dict(value,histogram_counts=hist)
            else:
                tiles=[]
                for begin in range(0,64,4):
                    items=[]
                    for tid in range(begin,begin+4):
                        box=rectangle((tid//8)*512,(tid%8)*512,512,512)
                        items.append(ee.Dictionary({"hist":reduce(image,ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),box).get("VV"),"valid":reduce(image,ee.Reducer.count().unweighted(),box).get("VV")}))
                    for item in ee.List(items).getInfo():tiles.append(dict(counts=counts(item.get("hist")),valid_pixels=int(item.get("valid") or 0),tile_pixels=262144))
                    print("TILES",date,begin+4,flush=True)
                payload=dict(bin_edges=edges,tiles=tiles,bmax_cutoff=task["bmax_cutoff"],threshold_range=task["threshold_range"])
                value=bmax_otsu(payload)
                pooled=[sum(tiles[i]["counts"][b] for i in value["selected_tiles"]) for b in range(256)]
                result[date]=dict(value,tile_valid_pixels=[t["valid_pixels"] for t in tiles],pooled_histogram_counts=pooled)
                Path(date+"_tile_inputs.json").write_text(json.dumps(payload),encoding="utf-8")
            water[date]=image.lt(value["threshold"]) if value["status"]=="OK" else ee.Image(0).updateMask(0)
            if value["status"]!="OK":result["status"]=value["status"]
        flood=water["post"].And(water["pre"].Not()).And(permanent.Not()).updateMask(known) if result["status"]=="OK" else ee.Image(0).updateMask(0)
        for date in ("pre","post"):result["outputs"][date+"_water"]=save_raster(water[date],date+"_water")
        result["outputs"]["flood"]=save_raster(flood,"flood")
    Path("result.json").write_text(json.dumps(result,allow_nan=False),encoding="utf-8")
    print("REFERENCE_COMPLETE",task["task_id"],result["status"],flush=True)

if __name__=="__main__":main()
