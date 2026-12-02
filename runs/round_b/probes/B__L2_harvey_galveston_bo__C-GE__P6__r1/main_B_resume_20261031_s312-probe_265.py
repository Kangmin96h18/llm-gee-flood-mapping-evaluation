import ee
cfg = {
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 70330, 0, -10, 721860],
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m",
  "county_asset_band": "b1",
}
raw_county = ee.Image(cfg['county_asset_id']).select(cfg['county_asset_band'])
county = raw_county.updateMask(raw_county.eq(1)).rename('county')
vv = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
valid = vv.multiply(0).add(1).rename('valid')

tr = cfg['window_transform']
geom = ee.Geometry.Rectangle([tr[2], tr[5] - 5120, tr[2] + 5120, tr[5]], proj=ee.Projection(cfg['crs']), geodesic=False)
r1 = vv.reduceRegion(
    reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
    geometry=geom, crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
).getInfo()
r2 = valid.reduceRegion(
    reducer=ee.Reducer.sum().unweighted(),
    geometry=geom, crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
).getInfo()
print("r1 len:", len(r1.get('VV') or []), "r2:", r2)
