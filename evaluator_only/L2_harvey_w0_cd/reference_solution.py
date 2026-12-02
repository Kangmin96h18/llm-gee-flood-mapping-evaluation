import json
import math
from pathlib import Path

def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return dict(status="NO_VALID_PIXELS", mean=None, std=None, threshold=None)
    mean = sum_d / n
    std = math.sqrt(max(sum_d2 / n - mean * mean, 0.0))
    return dict(status="OK", mean=mean, std=std, threshold=mean-k*std)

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
