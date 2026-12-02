import ee
import json

crs = "EPSG:5070"
win_geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], ee.Projection(crs), False)
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

post_img = ee.Image(post_id).select(['VV', 'VH'])
pre_img = ee.Image(pre_id).select(['VV', 'VH'])

s1_col = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(win_geom)
          .filterDate('2017-01-01', '2017-08-24')
          .filter(ee.Filter.eq('relativeOrbitNumber_start', 143))
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .select(['VV', 'VH']))

pre_med = s1_col.median()
pre_std = s1_col.reduce(ee.Reducer.stdDev())

merit = ee.Image('MERIT/Hydro/v1_0_1')
nasadem = ee.Image('NASA/NASADEM_HGT/001')
slope = ee.Terrain.slope(nasadem.select('elevation'))

diff_pair = post_img.subtract(pre_img).rename(['dVV_pair', 'dVH_pair'])
diff_med = post_img.subtract(pre_med).rename(['dVV_med', 'dVH_med'])

stack = ee.Image.cat([
    post_img.rename(['post_VV', 'post_VH']),
    pre_img.rename(['pre_VV', 'pre_VH']),
    pre_med.rename(['med_VV', 'med_VH']),
    diff_pair,
    diff_med,
    merit.select(['wat', 'hnd']),
    nasadem.select(['swb']),
    slope.rename(['slope'])
]).updateMask(county_mask)

stats = stack.reduceRegion(
    reducer=ee.Reducer.percentile([1, 2, 5, 10, 15, 25, 50, 75, 90, 95, 99]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

# Also check permanent water stats (where merit wat > 0 or nasadem swb > 0)
perm_water = merit.select('wat').gt(0).Or(nasadem.select('swb').gt(0))
water_stats = post_img.addBands(pre_med).updateMask(county_mask.And(perm_water)).reduceRegion(
    reducer=ee.Reducer.percentile([10, 25, 50, 75, 90]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

print(json.dumps({'stats': stats, 'water_stats': water_stats}))
