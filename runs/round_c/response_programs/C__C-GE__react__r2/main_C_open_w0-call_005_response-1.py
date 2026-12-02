import ee
import json

crs = "EPSG:5070"
win_geom = ee.Geometry.Rectangle([49850, 747460, 90810, 788420], ee.Projection(crs), False)
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_2017/harris" if False else "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
county_mask = county.eq(1)

pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

s1_col = (ee.ImageCollection('COPERNICUS/S1_GRD')
          .filterBounds(win_geom)
          .filterDate('2017-01-01', '2017-08-24')
          .filter(ee.Filter.eq('relativeOrbitNumber_start', 143))
          .filter(ee.Filter.eq('instrumentMode', 'IW'))
          .select(['VV', 'VH']))

def to_lin(img):
    return ee.Image(10.0).pow(img.divide(10.0))

def to_db(img):
    return img.log10().multiply(10.0)

post_s = to_db(to_lin(ee.Image(post_id).select(['VV', 'VH'])).focal_mean(20, 'circle', 'meters'))
pre_s = to_db(to_lin(ee.Image(pre_id).select(['VV', 'VH'])).focal_mean(20, 'circle', 'meters'))
med_s = to_db(s1_col.map(to_lin).median().focal_mean(20, 'circle', 'meters'))

merit = ee.Image('MERIT/Hydro/v1_0_1')
nasadem = ee.Image('NASA/NASADEM_HGT/001')
slope = ee.Terrain.slope(nasadem.select('elevation'))
hnd = merit.select('hnd')

perm_water = (merit.select('wat').gt(0)
              .Or(nasadem.select('swb').gt(0))
              .Or(med_s.select('VH').lt(-21.5).And(pre_s.select('VH').lt(-21.0))
                  .And(med_s.select('VV').lt(-15.0).Or(pre_s.select('VV').lt(-15.0)))))

# Baseline backscatter: weighted blend of multi-temporal median and immediate pre-event scene
base_VH = med_s.select('VH').multiply(0.6).add(pre_s.select('VH').multiply(0.4))
base_VV = med_s.select('VV').multiply(0.6).add(pre_s.select('VV').multiply(0.4))

dVH = post_s.select('VH').subtract(base_VH)
dVV = post_s.select('VV').subtract(base_VV)
dVH_pair = post_s.select('VH').subtract(pre_s.select('VH'))
dVV_pair = post_s.select('VV').subtract(pre_s.select('VV'))

# Check core and support flood candidates
topo_ok = slope.lt(8.0).And(hnd.lt(12.0))
valid_land = perm_water.Not().And(topo_ok)

# Core flood: strong specular drop in VH, or combined VV+VH drop
core_vh = post_s.select('VH').lt(-21.0).And(dVH.lt(-3.0)).And(dVH_pair.lt(-2.2))
core_vv_vh = (post_s.select('VH').lt(-20.0).And(post_s.select('VV').lt(-14.0))
              .And(dVH.lt(-2.2)).And(dVV.lt(-2.5)).And(dVH_pair.lt(-1.8)))
core = core_vh.Or(core_vv_vh).And(valid_land)

# Support flood (adjacent to core within 30m): slightly relaxed thresholds
support = (
    post_s.select('VH').lt(-20.0).And(dVH.lt(-2.2)).And(dVH_pair.lt(-1.5))
    .Or(post_s.select('VV').lt(-13.5).And(post_s.select('VH').lt(-19.5)).And(dVV.lt(-2.0)).And(dVH.lt(-1.5)))
).And(valid_land)

grown = core.focal_max(30, 'circle', 'meters').And(support).Or(core)
# Morphological cleanup: close small gaps (15m) then remove tiny isolated specks
cleaned = grown.focal_max(15, 'circle', 'meters').focal_min(15, 'circle', 'meters')
# Remove patches < 6 pixels using connectedPixelCount
comp = cleaned.selfMask().connectedPixelCount(16, True)
final_flood = cleaned.And(comp.gte(6)).unmask(0)

stats = ee.Image.cat([
    perm_water.rename('perm_water'),
    core.rename('core'),
    grown.rename('grown'),
    cleaned.rename('cleaned'),
    final_flood.rename('final_flood')
]).updateMask(county_mask).reduceRegion(
    reducer=ee.Reducer.mean(),
    geometry=win_geom,
    crs=crs,
    scale=20,
    maxPixels=1e8
).getInfo()

print(json.dumps(stats))
