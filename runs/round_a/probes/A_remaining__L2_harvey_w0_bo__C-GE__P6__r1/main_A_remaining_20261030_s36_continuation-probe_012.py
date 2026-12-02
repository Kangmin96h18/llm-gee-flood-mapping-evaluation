import ee

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
img = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
valid_img = img.multiply(0).add(1).rename("valid")

row, col = 0, 0
left, top = tr[2] + col * 10, tr[5] - row * 10
geom = ee.Geometry.Rectangle([left, top - 5120, left + 5120, top], proj=ee.Projection(crs), geodesic=False)
args = {'geometry': geom, 'crs': crs, 'crsTransform': tr, 'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}

h = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), **args).getInfo()
v = valid_img.reduceRegion(reducer=ee.Reducer.sum().unweighted(), **args).getInfo()
c = img.reduceRegion(reducer=ee.Reducer.count().unweighted(), **args).getInfo()
print("valid sum:", v, "count:", c, "hist len:", len(h.get("VV") or []))
