import ee
cfg = {
  "gee_project": "YOUR_EE_PROJECT",
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 70330, 0, -10, 721860],
  "width": 4096,
  "height": 4096,
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m",
  "county_asset_band": "b1",
}
ee.Initialize(project=cfg['gee_project'])
raw_county = ee.Image(cfg['county_asset_id']).select(cfg['county_asset_band'])
county = raw_county.updateMask(raw_county.eq(1)).rename('county')
vv = ee.Image(cfg['pre_id']).select('VV').toDouble().updateMask(county)
valid = vv.multiply(0).add(1).rename('valid')
comb = ee.Image.cat(vv, valid)

tr = cfg['window_transform']
rects = []
for i in range(8):
    for j in range(8):
        row, col = i * 512, j * 512
        left, top = tr[2] + col * 10, tr[5] - row * 10
        geom = ee.Geometry.Rectangle([left, top - 5120, left + 5120, top], proj=ee.Projection(cfg['crs']), geodesic=False)
        rects.append((i, j, geom))

# Test reducing a few tiles or all 64 tiles using ee.List / Dictionary or loop
# Wait: in probe we can test a single reduceRegion vs a dictionary of reduceRegions!
d = {}
for idx, (i, j, geom) in enumerate(rects[:8]):
    hist = vv.reduceRegion(
        reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
        geometry=geom, crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
    ).get('VV')
    cnt = vv.reduceRegion(
        reducer=ee.Reducer.count().unweighted(),
        geometry=geom, crs=cfg['crs'], crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False
    ).get('VV')
    d[str(idx)] = ee.Dictionary({'hist': hist, 'cnt': cnt})
info = ee.Dictionary(d).getInfo()
print("Got 8 tiles:", list(info.keys()), info['0']['cnt'])
