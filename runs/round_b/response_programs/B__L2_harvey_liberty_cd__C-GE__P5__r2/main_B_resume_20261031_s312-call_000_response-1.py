import ee
import json

ee.Initialize(project="YOUR_EE_PROJECT")
county_id = "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m"
raw = ee.Image(county_id).select("b1")
county = raw.updateMask(raw.eq(1)).rename("county")

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

pre = ee.Image(pre_id).select("VV").toDouble()
post = ee.Image(post_id).select("VV").toDouble()

d = post.subtract(pre).rename("d").updateMask(county)
d2 = d.multiply(d).rename("d2")
stats_img = ee.Image.cat([d.rename("n"), d, d2])

reducer = (ee.Reducer.count().unweighted()
           .combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
           .combine(ee.Reducer.sum().unweighted(), sharedInputs=False))

geom = ee.Geometry.Rectangle([95930, 829380 - 40960, 95930 + 40960, 829380],
                             proj=ee.Projection("EPSG:5070"), geodesic=False)

res = stats_img.reduceRegion(
    reducer=reducer,
    geometry=geom,
    crs="EPSG:5070",
    crsTransform=[10, 0, 95930, 0, -10, 829380],
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(res))
