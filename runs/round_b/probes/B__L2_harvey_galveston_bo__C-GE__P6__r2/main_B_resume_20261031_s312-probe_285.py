county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

tr = [10, 0, 70330, 0, -10, 721860]
crs = "EPSG:5070"
comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
dicts = [
    pre_img.reduceRegion(
        reducer=comb,
        geometry=ee.Geometry.Rectangle(
            [tr[2] + (k % 8) * 5120, tr[5] - (k // 8) * 5120 - 5120, tr[2] + (k % 8) * 5120 + 5120, tr[5] - (k // 8) * 5120],
            proj=ee.Projection(crs),
            geodesic=False
        ),
        crs=crs,
        crsTransform=tr,
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False
    )
    for k in range(64)
]

res = ee.List(dicts).getInfo()
print("len:", len(res))
print("res[0] count:", res[0].get("VV_count"))
print("res[35] count:", res[35].get("VV_count"))
