import ee
import json

crs = "EPSG:5070"
win_geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], ee.Projection(crs), False)
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

s1_col = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(win_geom)
          .filterDate('2016-09-01', '2017-08-24')
          .filter(ee.Filter.eq('relativeOrbitNumber_start', 143))
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .select(['VV', 'VH']))

def to_lin(img):
    return ee.Image(10.0).pow(img.divide(10.0))

def to_db(img):
    return img.log10().multiply(10.0)

post_s = to_db(to_lin(ee.Image(post_id).select(['VV', 'VH'])).focal_mean(20, 'circle', 'meters'))
pre_s = to_db(to_lin(ee.Image(pre_id).select(['VV', 'VH'])).focal_mean(20, 'circle', 'meters'))
med_db = s1_col.median().focal_mean(20, 'circle', 'meters')

merit = ee.Image('MERIT/Hydro/v1_0_1')
nasadem = ee.Image('NASA/NASADEM_HGT/001')

perm_merit = merit.select('wat').gt(0)
perm_swb = nasadem.select('swb').gt(0)

# How much of perm_merit had dry land backscatter pre-event (e.g. med_VH > -19) and dropped by > 3 dB to < -21 dB?
merit_dry_pre = perm_merit.And(med_db.select('VH').gt(-19.5)).And(pre_s.select('VH').gt(-19.5))
merit_flood = merit_dry_pre.And(post_s.select('VH').lt(-21.0)).And(post_s.select('VH').subtract(med_db.select('VH')).lt(-3.0))

# Also check histogram / Otsu-like bimodal separation of post_VH and dVH where dVH < -1.5
dVH_med = post_s.select('VH').subtract(med_db.select('VH'))
dVV_med = post_s.select('VV').subtract(med_db.select('VV'))
dVH_pair = post_s.select('VH').subtract(pre_s.select('VH'))
dVV_pair = post_s.select('VV').subtract(pre_s.select('VV'))

# Check hnd and slope on candidate flood pixels
slope = ee.Terrain.slope(nasadem.select('elevation'))
hnd = merit.select('hnd')

cand = post_s.select('VH').lt(-20.5).And(dVH_med.lt(-2.5)).And(perm_merit.Not())
cand_hnd = hnd.addBands(slope).updateMask(county_mask.And(cand)).reduceRegion(
    reducer=ee.Reducer.percentile([50, 75, 90, 95, 98, 99]),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

fractions = ee.Image.cat([
    merit_dry_pre.rename('merit_dry_pre'),
    merit_flood.rename('merit_flood'),
    perm_merit.And(perm_swb).rename('merit_and_swb'),
]).updateMask(county_mask).reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

print(json.dumps({'cand_topo': cand_hnd, 'fractions': fractions}))
