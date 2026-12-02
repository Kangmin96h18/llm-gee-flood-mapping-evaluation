import ee, json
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
ids = list(range(8))
rects = {idx: ee.Geometry.Rectangle([c + a * ((idx % 8) * ts), f + e_ * ((idx // 8) * ts) - ts * 10,
                                     c + a * ((idx % 8) * ts) + ts * 10, f + e_ * ((idx // 8) * ts)],
                                    proj=ee.Projection(cfg["crs"]), geodesic=False) for idx in ids}
args = {idx: {"geometry": rects[idx], "crs": cfg["crs"], "crsTransform": cfg["window_transform"],
              "maxPixels": 100000000, "tileScale": 4, "bestEffort": False} for idx in ids}
batch = {}
for idx in ids:
    batch["h%d" % idx] = vv.reduceRegion(reducer=r, **args[idx])
    batch["c%d" % idx] = vv.reduceRegion(reducer=cr, **args[idx])
res = ee.Dictionary(batch).getInfo()
out = {"counts": [res["c%d" % k] for k in ids]}
h0 = res["h0"]["VV"]
out["h0_none"] = h0 is None
if h0 is not None:
    out["h0_len"] = len(h0)
    out["h0_nz"] = sum(1 for p in h0 if p[1] != 0)
    out["h0_head"] = h0[:2]
    out["h0_nzsample"] = [p for p in h0 if p[1] != 0][:3]
    out["h0_sum"] = sum(p[1] for p in h0)
print(json.dumps(out))
