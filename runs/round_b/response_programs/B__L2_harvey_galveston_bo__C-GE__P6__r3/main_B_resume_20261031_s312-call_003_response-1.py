import ee
crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county.updateMask(county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble().updateMask(county)
both = pre.rename("pre").addBands(post.rename("post"))

def region(row, col, size=512):
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top], proj=ee.Projection(crs), geodesic=False)

comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)
dicts = []
for i in range(8):
    for j in range(8):
        dicts.append(both.reduceRegion(
            reducer=comb,
            geometry=region(i*512, j*512, 512),
            crs=crs,
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        ))
res = ee.List(dicts).getInfo()
print("len:", len(res), "keys0:", sorted(res[0].keys()), "pre_c0:", res[0]["pre_count"], "post_c0:", res[0]["post_count"])
