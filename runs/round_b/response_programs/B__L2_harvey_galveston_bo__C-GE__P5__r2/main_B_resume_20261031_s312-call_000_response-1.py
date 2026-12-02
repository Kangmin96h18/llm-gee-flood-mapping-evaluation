import ee, json

task = {
  "gee_project": "YOUR_EE_PROJECT",
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 70330, 0, -10, 721860],
  "width": 4096,
  "height": 4096,
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m",
  "county_asset_band": "b1",
}
ee.Initialize(project=task["gee_project"])
raw = ee.Image(task["county_asset_id"]).select(task["county_asset_band"])
county = raw.updateMask(raw.eq(1)).rename("county")
pre = ee.Image(task["pre_id"]).select("VV").toDouble().updateMask(county)

tr = task["window_transform"]
def tile_geom(i, j, size=512):
    row, col = i * size, j * size
    left, top = tr[2] + col * tr[0], tr[5] + row * tr[4]
    right, bottom = left + size * tr[0], top + size * tr[4]
    return ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(task["crs"]), geodesic=False)

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

r0 = pre.reduceRegion(
    reducer=reducer,
    geometry=tile_geom(0, 0),
    crs=task["crs"],
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

feats = [ee.Feature(tile_geom(i, j), {"tid": 8*i+j}) for i in range(8) for j in range(8)]
fc = ee.FeatureCollection(feats)
rr = pre.reduceRegions(
    collection=fc,
    reducer=reducer,
    crs=task["crs"],
    crsTransform=tr,
    tileScale=4
).getInfo()

f0 = [f["properties"] for f in rr["features"] if f["properties"]["tid"] == 0][0]
print("Equal?", r0.get("VV_count") == f0.get("count") and r0.get("VV_histogram") == f0.get("histogram"))
print("r0 keys:", r0.keys(), "f0 keys:", f0.keys())
print("r0 count:", r0.get("VV_count"), "f0 count:", f0.get("count"))
