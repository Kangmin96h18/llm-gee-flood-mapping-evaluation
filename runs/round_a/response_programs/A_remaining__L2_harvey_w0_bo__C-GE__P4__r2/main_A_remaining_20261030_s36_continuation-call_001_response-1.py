import ee
import json

ee.Initialize(project="YOUR_EE_PROJECT")

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

# Test 1 tile and 64 tiles in ee.List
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
        res = pre.reduceRegion(
            reducer=reducer,
            geometry=rect,
            crs=crs,
            crsTransform=transform,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
        rects.append(res)

info = ee.List(rects[:8]).getInfo()
print("First 8 tiles ok, len:", len(info), "keys:", info[0].keys(), "count0:", info[0].get("VV_count"))
