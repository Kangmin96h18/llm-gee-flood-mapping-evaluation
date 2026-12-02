import ee, json

cfg = {
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 95930, 0, -10, 829380],
  "width": 4096,
  "height": 4096,
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m",
  "county_asset_band": "b1",
}

raw = ee.Image(cfg['county_asset_id']).select(cfg['county_asset_band'])
county = raw.updateMask(raw.eq(1)).rename('county')
pre_img = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)

def region(cfg, row=0, col=0, size=512):
    tr = cfg['window_transform']
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)

feats = []
for i in range(8):
    for j in range(8):
        tid = 8 * i + j
        geom = region(cfg, i * 512, j * 512, 512)
        feats.append(ee.Feature(geom, {'tile_id': tid}))
fc = ee.FeatureCollection(feats)

# Compare reduceRegions vs single tile reduceRegion for tile 0 and tile 35
comb_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

r0 = pre_img.reduceRegion(
    reducer=comb_reducer,
    geometry=region(cfg, 0, 0, 512),
    crs=cfg['crs'],
    crsTransform=cfg['window_transform'],
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

r35 = pre_img.reduceRegion(
    reducer=comb_reducer,
    geometry=region(cfg, 4*512, 3*512, 512),
    crs=cfg['crs'],
    crsTransform=cfg['window_transform'],
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("r0 keys:", r0.keys(), "count:", r0.get('VV_count'))
print("r35 count:", r35.get('VV_count'))
