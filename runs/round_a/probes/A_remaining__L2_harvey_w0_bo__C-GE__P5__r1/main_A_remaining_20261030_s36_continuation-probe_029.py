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

r_comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

for name, img in [("pre", pre), ("post", post)]:
    info = []
    for i in range(8):
        row_info = ee.List([
            img.reduceRegion(
                reducer=r_comb,
                geometry=tile_rect(i, j),
                crs=crs,
                crsTransform=window_transform,
                maxPixels=100000000,
                tileScale=4,
                bestEffort=False
            )
            for j in range(8)
        ]).getInfo()
        info = info + row_info
    non_zero_tiles = sum(1 for d in info if d.get("VV_count", 0) > 0)
    eligible_tiles = sum(1 for d in info if 2 * d.get("VV_count", 0) >= 262144)
    print(name, "non_zero:", non_zero_tiles, "eligible:", eligible_tiles)
