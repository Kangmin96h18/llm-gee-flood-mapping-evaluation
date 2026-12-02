import ee, time

t0 = time.time()
task = {
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 70330, 0, -10, 721860],
  "width": 4096,
  "height": 4096,
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
}
raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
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

res = {}
for i in range(8):
    row_dict = ee.Dictionary({
        str(8*i+j): pre.reduceRegion(
            reducer=reducer,
            geometry=tile_geom(i, j),
            crs=task["crs"],
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
        for j in range(8)
    }).getInfo()
    res.update(row_dict)
print("Done 64 tiles in", round(time.time() - t0, 2), "s. Total valid:", sum(v["VV_count"] for v in res.values()))
