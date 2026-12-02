import ee
import json

crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
tile_size = 512
n_rows = height // tile_size
n_cols = width // tile_size

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre_vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

proj = ee.Projection(crs)
a, b, c, d, e, f = wt

tiles = []
for i in range(n_rows):
    for j in range(n_cols):
        r0 = i * tile_size
        r1 = (i + 1) * tile_size
        c0 = j * tile_size
        c1 = (j + 1) * tile_size
        x0 = c + c0 * a
        x1 = c + c1 * a
        y0 = f + r0 * e
        y1 = f + r1 * e
        xmin, xmax = min(x0, x1), max(x0, x1)
        ymin, ymax = min(y0, y1), max(y0, y1)
        geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=proj, geodesic=False)
        res = pre_vv.reduceRegion(
            reducer=reducer,
            geometry=geom,
            crs=crs,
            crsTransform=wt,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
        tiles.append(res)

info = ee.List(tiles).getInfo()
print("Got tiles:", len(info), "first:", list(info[0].keys()), info[0]["VV_count"])
