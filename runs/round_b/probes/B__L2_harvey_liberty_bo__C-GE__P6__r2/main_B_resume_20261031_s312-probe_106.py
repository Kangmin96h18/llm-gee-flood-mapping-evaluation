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

pair = ee.Image.cat(pre.multiply(0).add(1).rename("valid"), pre.rename("VV"))
reducer = ee.Reducer.sum().unweighted().combine(
    ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), sharedInputs=False
)
r0 = [
    pair.reduceRegion(
        reducer=reducer, geometry=region(0, col, 512),
        crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
    ).getInfo()
    for col in range(0, 4096, 512)
]
print("len:", len(r0), "keys:", sorted(r0[0].keys()), "valid0:", r0[0]["valid"], "hist_len0:", len(r0[0]["VV"]))
