import ee
import json
import math

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
w, h = 4096, 4096
left, top = tr[2], tr[5]
geom = ee.Geometry.Rectangle([left, top - h * 10, left + w * 10, top], proj=ee.Projection(crs), geodesic=False)

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()
wc = ee.Image("JRC/GSW1_4/YearlyHistory/2016").select("waterClass")
obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")

d = post.subtract(pre).toDouble().updateMask(county).rename("d")
threshold = -4.231528785389786

known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
         .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
permanent = wc.eq(3).unmask(0)

flood = d.lt(threshold).And(permanent.Not()).updateMask(known).updateMask(county).rename("flood")
hist = flood.reduceRegion(
    reducer=ee.Reducer.frequencyHistogram().unweighted(),
    geometry=geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(hist))
