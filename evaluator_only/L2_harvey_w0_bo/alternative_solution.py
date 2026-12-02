"""Reference B (pure Python, cumulative omega/mu form, math.fsum). Independent of reference A.

Uses the classical Otsu form sigma_B^2(s) = (mu_T*omega - mu)^2 / (omega*(1 - omega)),
with omega and mu the cumulative probability and first moment, divided by a two-pass
total variance.
"""

import json
import math
from pathlib import Path

TIE = 1e-12


def fail(status, tile_bmax=None, selected=None):
    return {"status": status, "tile_bmax": tile_bmax, "selected_tiles": selected,
            "split_index": None, "threshold": None, "criterion": None}


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def curve(centres, counts, candidates):
    total = math.fsum(counts)
    if total <= 0 or sum(1 for c in counts if c > 0) < 2:
        return None
    p = [c / total for c in counts]
    mu_t = math.fsum(pi * x for pi, x in zip(p, centres))
    var_t = math.fsum(pi * (x - mu_t) ** 2 for pi, x in zip(p, centres))
    out = {}
    for s in candidates:
        if math.fsum(counts[: s + 1]) <= 0 or math.fsum(counts[s + 1:]) <= 0:
            continue
        omega = math.fsum(p[: s + 1])
        mu = math.fsum(pi * x for pi, x in zip(p[: s + 1], centres[: s + 1]))
        out[s] = (mu_t * omega - mu) ** 2 / (omega * (1 - omega)) / var_t
    return out


def solve(data):
    try:
        edges, tiles = data["bin_edges"], data["tiles"]
        cutoff, (lo, hi) = data["bmax_cutoff"], data["threshold_range"]
    except (TypeError, KeyError, ValueError):
        return fail("INVALID_INPUT")
    if not (isinstance(edges, list) and len(edges) >= 2 and all(map(is_num, edges))):
        return fail("INVALID_INPUT")
    if any(edges[i + 1] <= edges[i] for i in range(len(edges) - 1)):
        return fail("INVALID_INPUT")
    if not (is_num(cutoff) and 0 < cutoff < 1 and is_num(lo) and is_num(hi) and lo <= hi):
        return fail("INVALID_INPUT")
    if not isinstance(data["threshold_range"], list) or not isinstance(tiles, list) or not tiles:
        return fail("INVALID_INPUT")
    nb = len(edges) - 1
    for t in tiles:
        try:
            c, v, n = t["counts"], t["valid_pixels"], t["tile_pixels"]
        except (TypeError, KeyError):
            return fail("INVALID_INPUT")
        if not (isinstance(c, list) and len(c) == nb and all(map(is_num, c)) and all(x >= 0 for x in c)):
            return fail("INVALID_INPUT")
        if not (is_int(v) and is_int(n) and n > 0 and 0 <= v <= n):
            return fail("INVALID_INPUT")
    centres = [(edges[i] + edges[i + 1]) / 2 for i in range(nb)]
    candidates = [s for s in range(nb - 1) if lo <= edges[s + 1] <= hi]
    bmax = []
    for t in tiles:
        if t["valid_pixels"] * 2 < t["tile_pixels"]:
            bmax.append(None)
            continue
        cv = curve(centres, t["counts"], candidates)
        bmax.append(max(cv.values()) if cv else None)
    selected = [i for i in range(len(tiles)) if bmax[i] is not None and bmax[i] > cutoff]
    if not selected:
        return fail("NO_BIMODAL_TILE", bmax, [])
    pooled = [math.fsum(tiles[i]["counts"][b] for i in selected) for b in range(nb)]
    cv = curve(centres, pooled, candidates)
    best = max(cv.values())
    s = min(k for k in cv if cv[k] >= best - TIE)
    return {"status": "OK", "tile_bmax": bmax, "selected_tiles": selected,
            "split_index": s, "threshold": float(edges[s + 1]), "criterion": cv[s]}



def bmax_otsu(payload):
    return solve(payload)

def main():
    import ee
    from runner_io_main import get_inputs,save_raster
    cfg=json.loads(Path("task.json").read_text(encoding="utf-8"));supplied=get_inputs()
    t=cfg["window_transform"];county=supplied["county_mask"]
    pre=ee.Image(cfg["pre_id"]).select(["VV"]);post=ee.Image(cfg["post_id"]).select(["VV"])
    def box(r0,c0,r1,c1):
        return ee.Geometry.Rectangle([t[2]+t[0]*c0,t[5]+t[4]*r1,t[2]+t[0]*c1,t[5]+t[4]*r0],proj=ee.Projection(cfg["crs"]),geodesic=False)
    whole=box(0,0,cfg["height"],cfg["width"])
    def aggregate(im,reducer,geometry):
        return im.updateMask(county).reduceRegion(reducer=reducer,geometry=geometry,crs=cfg["crs"],crsTransform=t,maxPixels=100000000,tileScale=4,bestEffort=False)
    def unpack(table):
        if table is None or table==[]:return [0 for _ in range(256)]
        if len(table)!=256 or any(len(row)!=2 or row[0]!=-40+i*50/256 or row[1]!=int(row[1]) or row[1]<0 for i,row in enumerate(table)):raise ValueError("bad histogram")
        return list(map(lambda pair:int(pair[1]),table))
    classes=supplied["jrc_waterclass"];observed=supplied["jrc_valid_obs"]
    known_classes=classes.eq(1).Or(classes.eq(2)).Or(classes.eq(3)).unmask(0)
    known=known_classes.Or(classes.mask().Not().And(observed.unmask(0).gt(0)))
    permanent=classes.unmask(0).eq(3)
    def binary(predicate,valid):return ee.Image(0).where(predicate,1).updateMask(valid).updateMask(county)
    output={"outputs":{}}
    if cfg["contract"]=="change_detection":
        difference=post.toDouble().subtract(pre.toDouble())
        reducer=ee.Reducer.sum().unweighted().combine(ee.Reducer.count().unweighted(),sharedInputs=True)
        stats=aggregate(difference.rename("d").addBands(difference.pow(2).rename("d2")),reducer,whole).getInfo()
        size=int(stats.get("d_count") or 0);total=stats.get("d_sum") or 0;squares=stats.get("d2_sum") or 0
        answer=cd_threshold(size,total,squares,cfg["k"])
        output.update(answer,n=size,sum_d=total,sum_d2=squares)
        valid=pre.mask().And(post.mask()).And(known)
        flood=binary(difference.lt(answer["threshold"]).And(permanent.Not()),valid) if size else ee.Image(0).updateMask(0)
    else:
        boundaries=[-40+(50*b)/256 for b in range(257)];water={}
        for date,im in (("post",post),("pre",pre)):
            if cfg["contract"]=="kittler_main":
                h=unpack(aggregate(im,ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),whole).get("VV").getInfo())
                answer=kittler_split(h,boundaries,cfg["threshold_range"]);output[date]=dict(answer,histogram_counts=h)
            else:
                tiles=[None]*64
                for blockrow in range(7,-1,-1):
                    for half in (4,0):
                        dictionary={}
                        for col in range(half,half+4):
                            tid=blockrow*8+col;geometry=box(512*blockrow,512*col,512*(blockrow+1),512*(col+1))
                            dictionary[str(tid)]=ee.Dictionary({"h":aggregate(im,ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),geometry).get("VV"),"v":aggregate(im,ee.Reducer.count().unweighted(),geometry).get("VV")})
                        fetched=ee.Dictionary(dictionary).getInfo()
                        for key,stats in fetched.items():tiles[int(key)]={"counts":unpack(stats.get("h")),"valid_pixels":int(stats.get("v") or 0),"tile_pixels":512**2}
                        print("ALTERNATIVE_TILES",date,blockrow,half,flush=True)
                payload={"tiles":tiles,"bin_edges":boundaries,"threshold_range":cfg["threshold_range"],"bmax_cutoff":cfg["bmax_cutoff"]}
                answer=bmax_otsu(payload)
                pool=[int(math.fsum(tiles[index]["counts"][b] for index in answer["selected_tiles"])) for b in range(256)]
                output[date]=dict(answer,tile_valid_pixels=[tile["valid_pixels"] for tile in tiles],pooled_histogram_counts=pool)
                Path(date+"_tile_inputs.json").write_text(json.dumps(payload),encoding="utf-8")
            water[date]=binary(im.lt(answer["threshold"]),im.mask()) if answer["status"]=="OK" else ee.Image(0).updateMask(0)
        output["status"]="OK" if all(output[d]["status"]=="OK" for d in ("pre","post")) else ("NO_VALID_SPLIT" if cfg["contract"]=="kittler_main" else "NO_BIMODAL_TILE")
        if cfg["contract"]=="kittler_main":output["task_id"]=cfg["task_id"]
        flood=binary(water["post"].eq(1).And(water["pre"].eq(0)).And(permanent.eq(0)),water["post"].mask().And(water["pre"].mask()).And(known)) if output["status"]=="OK" else ee.Image(0).updateMask(0)
        for date in ("post","pre"):output["outputs"][date+"_water"]=save_raster(water[date],date+"_water")
    output["outputs"]["flood"]=save_raster(flood,"flood")
    Path("result.json").write_text(json.dumps(output,allow_nan=False),encoding="utf-8")
    print("ALTERNATIVE_COMPLETE",cfg["task_id"],output["status"],flush=True)

if __name__=="__main__":main()
