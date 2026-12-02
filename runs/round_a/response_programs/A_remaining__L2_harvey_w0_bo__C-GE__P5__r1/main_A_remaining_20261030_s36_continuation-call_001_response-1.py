import ee

crs = "EPSG:5070"
window_transform = [10, 0, 49850, 0, -10, 788420]
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)

def tile_rect(i, j):
    left = window_transform[2] + j * 512 * 10
    top = window_transform[5] - i * 512 * 10
    return ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)

r_comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

g0 = tile_rect(0, 0)
res1 = pre.reduceRegion(
    reducer=r_comb,
    geometry=g0,
    crs=crs,
    crsTransform=window_transform,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

fc = ee.FeatureCollection([ee.Feature(tile_rect(i, j), {'id': 8*i+j}) for i in range(8) for j in range(8)])
res_all = pre.reduceRegions(
    collection=fc,
    reducer=r_comb,
    crs=crs,
    crsTransform=window_transform,
    tileScale=4
).getInfo()

f0 = [f['properties'] for f in res_all['features'] if f['properties']['id'] == 0][0]
print("res1 == f0:", res1['VV_histogram'] == f0['VV_histogram'], res1['VV_count'] == f0['VV_count'])
print("f0 count:", f0['VV_count'])
