import ee

crs = "EPSG:5070"
wt = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
tile_size = 512
n_rows = height // tile_size
n_cols = width // tile_size

county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre_vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)
post_vv = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").updateMask(county)

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

proj = ee.Projection(crs)
a, b, c, d, e, f = wt

def make_geom(i, j):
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
    return ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], proj=proj, geodesic=False)

geoms = [make_geom(i, j) for i in range(n_rows) for j in range(n_cols)]
pre_tiles = [
    pre_vv.reduceRegion(
        reducer=reducer, geometry=g, crs=crs, crsTransform=wt,
        maxPixels=100000000, tileScale=4, bestEffort=False
    ) for g in geoms
]
post_tiles = [
    post_vv.reduceRegion(
        reducer=reducer, geometry=g, crs=crs, crsTransform=wt,
        maxPixels=100000000, tileScale=4, bestEffort=False
    ) for g in geoms
]

pre_flat = [item for k in range(0, 64, 4) for item in ee.List(pre_tiles[k:k+4]).getInfo()]
post_flat = [item for k in range(0, 64, 4) for item in ee.List(post_tiles[k:k+4]).getInfo()]
print("pre[-1] hist row 0:", pre_flat[-1]["VV_histogram"][0], "len:", len(pre_flat[-1]["VV_histogram"]))
print("post[-1] hist row 0:", post_flat[-1]["VV_histogram"][0], "len:", len(post_flat[-1]["VV_histogram"]))
