import ee, json, time
cfg = {"crs": "EPSG:5070", "window_transform": [10, 0, 49850, 0, -10, 788420],
       "county_asset_id": "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample",
       "county_asset_band": "b1",
       "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"}
county = ee.Image(cfg["county_asset_id"]).select(cfg["county_asset_band"])
vv = ee.Image(cfg["post_id"]).select("VV").updateMask(county)
r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
cr = ee.Reducer.count()
a, b, c, d, e_, f = cfg["window_transform"]
ts = 512
rects = {}
for idx in range(8):
    i = idx // 8
    j = idx % 8
    left = c + a * (j * ts)
    top = f + e_ * (i * ts)
    rects[idx] = ee.Geometry.Rectangle([left, top - ts * 10, left + ts * 10, top],
                                       proj=ee.Projection(cfg["crs"]), geodesic=False)
batch = {}
t0 = time.time()
for idx in range(8):
    args = {"geometry": rects[idx], "crs": cfg["crs"], "crsTransform": cfg["window_transform"],
            "maxPixels": 100000000, "tileScale": 4, "bestEffort": False}
    batch["h%d" % idx] = vv.reduceRegion(reducer=r, **args)
    batch["c%d" % idx] = vv.reduceRegion(reducer=cr, **args)
res = ee.Dictionary(batch).getInfo()
t1 = time.time()
out = {"elapsed": t1 - t0,
       "counts": [res["c%d" % k] for k in range(8)]}
h0 = res["h0"]["VV"]
out["h0_type"] = type(h0).__name__
out["h0_len"] = len(h0) if h0 is not None else None
out["h0_nz"] = sum(1 for p in h0 if p[1] != 0) if h0 is not None else None
out["h0_head"] = h0[:2] if h0 is not None else None
out["h0_sample"] = [p for p in h0 if p[1] != 0][:3] if h0 is not None else None
print(json.dumps(out))
