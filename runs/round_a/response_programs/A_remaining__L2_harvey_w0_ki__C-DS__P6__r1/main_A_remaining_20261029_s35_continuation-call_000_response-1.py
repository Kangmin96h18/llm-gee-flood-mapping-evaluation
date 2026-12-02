import ee
ee.Initialize(project='YOUR_EE_PROJECT')
cfg = {
 'crs': 'EPSG:5070',
 'transform': [10, 0, 49850, 0, -10, 788420],
 'county_asset_id': 'projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample',
 'county_asset_band': 'b1',
 'pre_id': 'COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566',
}
a,b,c,d,e,f = cfg['transform']
W,H = 512,512
geom = ee.Geometry.Rectangle([c, f+e*H, c+a*W, f], proj=ee.Projection(cfg['crs']), geodesic=False)
raw = ee.Image(cfg['county_asset_id']).select(cfg['county_asset_band'])
county = raw.updateMask(raw.eq(1)).rename('county')
img = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county).rename('VV')
info = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(),
    geometry=geom, crs=cfg['crs'], crsTransform=cfg['transform'],
    maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print('TYPE', type(info))
if isinstance(info, dict):
    print('KEYS', list(info.keys()))
    v = info.get('VV')
    print('LEN', None if v is None else len(v))
    print('HEAD', None if not v else v[:4])
    print('TAIL', None if not v else v[-2:])
# mask semantics
empty = ee.Image.constant(0).toDouble().selfMask().rename('water')
rgeom = ee.Geometry.Rectangle([c, f-32*10, c+32*10, f], proj=ee.Projection(cfg['crs']), geodesic=False)
rargs = dict(geometry=rgeom, crs=cfg['crs'], crsTransform=cfg['transform'], maxPixels=100000000, tileScale=4, bestEffort=False)
print('EMPTY_MASK_MAX', empty.mask().reduceRegion(ee.Reducer.max(), **rargs).getInfo())
print('EMPTY_VAL', empty.unmask(0).reduceRegion(ee.Reducer.max(), **rargs).getInfo())
boolimg = ee.Image.constant(1).updateMask(ee.Image.constant(0).gt(0))
print('UPDATEMASK_FALSE_MAX', boolimg.mask().reduceRegion(ee.Reducer.max(), **rargs).getInfo())
print('MASK_VAL', county.mask().unmask(0).reduceRegion(ee.Reducer.max(), **rargs).getInfo())
