import ee

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
img = ee.Image(pre_id).select("VV").toDouble().updateMask(county)
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

dicts = {}
for i in range(8):
    for j in range(8):
        row, col = i * 512, j * 512
        left, top = tr[2] + col * 10, tr[5] - row * 10
        geom = ee.Geometry.Rectangle([left, top - 5120, left + 5120, top], proj=ee.Projection(crs), geodesic=False)
        args = {'geometry': geom, 'crs': crs, 'crsTransform': tr, 'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}
        dicts[str(8 * i + j)] = img.reduceRegion(reducer=red, **args)

info = ee.Dictionary(dicts).getInfo()
print("Fetched tiles:", len(info))
print("Tile 0:", info["0"])
print("Tile 36 count:", info["36"]["VV_count"], "hist len:", len(info["36"]["VV_histogram"]))
