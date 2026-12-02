import ee

county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county.updateMask(county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

fc = ee.FeatureCollection([
    ee.Feature(
        ee.Geometry.Rectangle(
            [tr[2] + (512 * j) * 10, tr[5] - (512 * i + 512) * 10, tr[2] + (512 * j + 512) * 10, tr[5] - (512 * i) * 10],
            proj=ee.Projection(crs),
            geodesic=False
        ),
        {"tid": 8 * i + j}
    )
    for i in range(8) for j in range(8)
])

res_fc = pre.reduceRegions(collection=fc, reducer=reducer, crs=crs, crsTransform=tr, tileScale=4).getInfo()
props = {f["properties"]["tid"]: f["properties"] for f in res_fc["features"]}

# Compare a batch of 8 reduceRegion calls on row 4 (tiles 32..39)
batch = [
    pre.reduceRegion(
        reducer=reducer,
        geometry=ee.Geometry.Rectangle(
            [tr[2] + (512 * j) * 10, tr[5] - (512 * 4 + 512) * 10, tr[2] + (512 * j + 512) * 10, tr[5] - (512 * 4) * 10],
            proj=ee.Projection(crs),
            geodesic=False
        ),
        crs=crs,
        crsTransform=tr,
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False
    )
    for j in range(8)
]
res_batch = ee.List(batch).getInfo()
matches = [
    (props[32 + j].get("count") == res_batch[j].get("VV_count") and props[32 + j].get("histogram") == res_batch[j].get("VV_histogram"))
    for j in range(8)
]
print("matches:", matches, "sample count:", res_batch[3].get("VV_count"))
