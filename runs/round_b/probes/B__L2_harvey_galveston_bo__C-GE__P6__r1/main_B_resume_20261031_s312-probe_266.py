import ee
cfg = {
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 70330, 0, -10, 721860],
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m",
  "county_asset_band": "b1",
}
raw_county = ee.Image(cfg['county_asset_id']).select(cfg['county_asset_band'])
county = raw_county.updateMask(raw_county.eq(1)).rename('county')
vv_pre = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
valid_pre = vv_pre.multiply(0).add(1).rename('valid')

tr = cfg['window_transform']
d = {}
for idx in range(64):
    i, j = idx // 8, idx % 8
    row, col = i * 512, j * 512
    left, top = tr[2] + col * 10, tr[5] - row * 10
    geom = ee.Geometry.Rectangle([left, top - 5120, left + 5120, top], proj=ee.Projection(cfg['crs']), geodesic=False)
    h = vv_pre.reduceRegion(
        reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
        geometry=geom, crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
    ).get('VV')
    v = valid_pre.reduceRegion(
        reducer=ee.Reducer.sum().unweighted(),
        geometry=geom, crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
    ).get('valid')
    d[str(idx)] = ee.Dictionary({'h': h, 'v': v})

res = ee.Dictionary(d).getInfo()
print("Done 64 tiles, tile 0 v:", res['0']['v'], "tile 30 v:", res['30']['v'])
