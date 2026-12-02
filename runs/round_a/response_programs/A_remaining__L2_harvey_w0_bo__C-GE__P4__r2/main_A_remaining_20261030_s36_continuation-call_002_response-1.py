import ee
import json

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").updateMask(county)

comb_img = pre.rename("pre").addBands(post.rename("post"))

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

proj = ee.Projection(crs)
a, b, c, d, e, f = transform
rects = []
for i in range(8):
    for j in range(8):
        col0 = 512 * j
        col1 = 512 * (j + 1)
        row0 = 512 * i
        row1 = 512 * (i + 1)
        x0 = c + a * col0
        x1 = c + a * col1
        y0 = f + e * row0
        y1 = f + e * row1
        xmin, xmax = min(x0, x1), max(x0, x1)
        ymin, ymax = min(y0, y1), max(y0, y1)
        rect = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=proj, geodesic=False)
        res = comb_img.reduceRegion(
            reducer=reducer,
            geometry=rect,
            crs=crs,
            crsTransform=transform,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
        rects.append(res)

info = ee.List(rects).getInfo()
print("All 64 tiles ok! len:", len(info), "keys:", list(info[0].keys()), "pre_count0:", info[0].get("pre_count"), "post_count0:", info[0].get("post_count"))
