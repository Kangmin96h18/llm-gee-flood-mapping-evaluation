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

post_s = to_db(to_lin(ee.Image(post_id).select(['VV', 'VH'])).focal_mean(25, 'circle', 'meters'))
pre_s = to_db(to_lin(ee.Image(pre_id).select(['VV', 'VH'])).focal_mean(25, 'circle', 'meters'))

med_db = s1_col.median().focal_mean(25, 'circle', 'meters')
std_db = s1_col.reduce(ee.Reducer.stdDev()).rename(['VV_std', 'VH_std']).focal_mean(25, 'circle', 'meters')

merit = ee.Image('MERIT/Hydro/v1_0_1')
nasadem = ee.Image('NASA/NASADEM_HGT/001')

perm_merit = merit.select('wat').gt(0)
perm_swb = nasadem.select('swb').gt(0)
perm_sar = med_db.select('VH').lt(-22.0).And(med_db.select('VV').lt(-15.5)).And(pre_s.select('VH').lt(-21.5))
perm_any = perm_merit.Or(perm_swb).Or(perm_sar)

dVH_med = post_s.select('VH').subtract(med_db.select('VH'))
dVV_med = post_s.select('VV').subtract(med_db.select('VV'))
dVH_pair = post_s.select('VH').subtract(pre_s.select('VH'))
dVV_pair = post_s.select('VV').subtract(pre_s.select('VV'))

zVH = dVH_med.divide(std_db.select('VH_std').max(0.75))
zVV = dVV_med.divide(std_db.select('VV_std').max(0.75))

c1 = post_s.select('VH').lt(-21.0).And(dVH_med.lt(-3.0))
c2 = post_s.select('VH').lt(-20.5).And(dVH_med.lt(-2.5)).And(dVH_pair.lt(-2.0))
c3 = (post_s.select('VH').lt(-21.0).And(dVH_med.lt(-2.5))).Or(post_s.select('VV').lt(-14.5).And(dVV_med.lt(-2.5)))
c4 = zVH.lt(-2.5).And(post_s.select('VH').lt(-19.5))
c5 = (zVH.lt(-2.0).And(post_s.select('VH').lt(-20.0))).Or(zVV.lt(-2.0).And(post_s.select('VV').lt(-14.0)))
c6 = post_s.select('VH').lt(-20.0).And(dVH_med.lt(-2.0)).And(dVH_pair.lt(-2.0))

test_img = ee.Image.cat([
    perm_merit.rename('p_merit'),
    perm_swb.rename('p_swb'),
    perm_sar.rename('p_sar'),
    perm_any.rename('p_any'),
    c1.And(perm_any.Not()).rename('c1'),
    c2.And(perm_any.Not()).rename('c2'),
    c3.And(perm_any.Not()).rename('c3'),
    c4.And(perm_any.Not()).rename('c4'),
    c5.And(perm_any.Not()).rename('c5'),
    c6.And(perm_any.Not()).rename('c6'),
]).updateMask(county_mask)

means = test_img.reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=30,
    maxPixels=1e8
).getInfo()

print(json.dumps(means))
