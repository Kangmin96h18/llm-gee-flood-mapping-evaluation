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
vv_pre = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
valid_pre = vv_pre.multiply(0).add(1).rename('valid')
comb_img = ee.Image.cat(vv_pre, valid_pre)
comb_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().forEachBand(vv_pre).combine(
    reducer2=ee.Reducer.sum().unweighted().forEachBand(valid_pre), sharedInputs=False
)

tr = cfg['window_transform']
for idx in range(16):
    i, j = idx // 8, idx % 8
    row, col = i * 512, j * 512
    left, top = tr[2] + col * 10, tr[5] - row * 10
    geom = ee.Geometry.Rectangle([left, top - 5120, left + 5120, top], proj=ee.Projection(cfg['crs']), geodesic=False)
    r = comb_img.reduceRegion(
        reducer=comb_red,
        geometry=geom, crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
    ).getInfo()
print("16 tiles done, last r valid:", r.get('valid'))
