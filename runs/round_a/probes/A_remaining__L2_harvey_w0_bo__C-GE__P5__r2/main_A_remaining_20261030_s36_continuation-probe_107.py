import ee, json

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post = ee.Image(post_id).select("VV").toDouble().updateMask(county)

def tile_rect(i, j):
    row = 512 * i
    col = 512 * j
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + 512 * tr[0]
    bottom = top + 512 * tr[4]
    return ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(crs), geodesic=False)

hist_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
count_reducer = ee.Reducer.count().unweighted()
combined = hist_reducer.combine(count_reducer, sharedInputs=True)

pre_list = ee.List([
    pre.reduceRegion(
        reducer=combined,
        geometry=tile_rect(i, j),
        crs=crs,
        crsTransform=tr,
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False
    )
    for i in range(8) for j in range(8)
]).getInfo()

print("Got pre_list len:", len(pre_list))
non_zero = [idx for idx, d in enumerate(pre_list) if d.get("VV_count", 0) > 0]
print("Non-zero tiles:", len(non_zero), non_zero[:10])
