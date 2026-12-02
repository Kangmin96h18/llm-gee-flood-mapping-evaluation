import ee

crs = "EPSG:5070"
window_transform = [10, 0, 49850, 0, -10, 788420]
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
post = ee.Image(post_id).select("VV").toDouble().updateMask(county)

def tile_rect(i, j):
    left = window_transform[2] + j * 512 * 10
    top = window_transform[5] - i * 512 * 10
    return ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)

r_hist = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
r_cnt = ee.Reducer.count().unweighted()

def fetch_date(img):
    hists = []
    cnts = []
    for i in range(8):
        for j0 in (0, 4):
            batch = ee.List([
                ee.List([
                    img.reduceRegion(reducer=r_hist, geometry=tile_rect(i, j), crs=crs, crsTransform=window_transform, maxPixels=100000000, tileScale=4, bestEffort=False),
                    img.reduceRegion(reducer=r_cnt, geometry=tile_rect(i, j), crs=crs, crsTransform=window_transform, maxPixels=100000000, tileScale=4, bestEffort=False)
                ])
                for j in range(j0, j0 + 4)
            ]).getInfo()
            for pair in batch:
                hists = hists + [pair[0].get("VV")]
                cnts = cnts + [int(pair[1].get("VV") or 0)]
    return hists, cnts

h_pre, c_pre = fetch_date(pre)
h_post, c_post = fetch_date(post)
print("pre valid sum:", sum(c_pre), "post valid sum:", sum(c_post))
