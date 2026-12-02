
import ee
crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()
D = post.subtract(pre)
wc = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.calendarRange(2016, 2016, "year")).first().select("waterClass")
vo = ee.ImageCollection("JRC/GSW1_4/Metadata").select("valid_obs").mosaic()
MISS = -999
wcv = wc.unmask(MISS, False)
vov = vo.unmask(0, False)
known = wcv.gte(1).And(wcv.lte(3)).Or(wcv.eq(MISS).And(vov.gt(0)))
perm = wcv.eq(3)
dom = D.updateMask(county)
si = ee.Image.constant(1.0).rename("n").addBands(dom.rename("d")).addBands(dom.multiply(dom).rename("d2")).updateMask(dom)
red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
geom = ee.Geometry.Rectangle([60050, 777460, 62610, 780020], proj=ee.Projection(crs), geodesic=False)
res = si.reduceRegion(reducer=red, geometry=geom, crs=crs, crsTransform=wt, bestEffort=False, maxPixels=100000000, tileScale=4).getInfo()
print("stats block:", res)
n = res["n_count"]
mean = res["d_sum"] / n
var = res["d2_sum"] / n - mean * mean
std = math_sqrt = None
import math
std = math.sqrt(max(var, 0.0))
T = mean - 1.5 * std
print("mean", mean, "std", std, "T", T)
cls = ee.Image.constant(0).where(D.lt(T).And(perm.eq(0)), 1).updateMask(dom).updateMask(known)
cr = cls.addBands(known.rename("known")).addBands(dom.mask().rename("dom")).addBands(county.mask().rename("cty")).addBands(perm.rename("perm"))
rr = cr.reduceRegion(reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True), geometry=geom, crs=crs, crsTransform=wt, bestEffort=False, maxPixels=100000000, tileScale=4).getInfo()
print("counts:", rr)
