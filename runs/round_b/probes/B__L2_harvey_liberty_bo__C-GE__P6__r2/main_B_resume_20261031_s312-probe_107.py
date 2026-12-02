import ee, math, json
crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = raw.updateMask(raw.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

def region(row, col, size=512):
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(crs), geodesic=False)

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
r64 = [
    pre.reduceRegion(
        reducer=reducer, geometry=region(row, col, 512),
        crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
    ).getInfo()
    for row in range(0, 4096, 512)
    for col in range(0, 4096, 512)
]
print("done 64 tiles, keys:", sorted(r64[0].keys()), "c0:", r64[0]["VV_count"], "h0_len:", len(r64[0]["VV_histogram"]))
