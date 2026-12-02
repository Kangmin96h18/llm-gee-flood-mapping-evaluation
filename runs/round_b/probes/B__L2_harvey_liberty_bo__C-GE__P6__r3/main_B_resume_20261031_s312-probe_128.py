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
post_img = ee.Image(cfg['post_id']).select('VV').toDouble().updateMask(county)

def region(cfg, row=0, col=0, size=512):
    tr = cfg['window_transform']
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(cfg['crs']), geodesic=False)

def reduction_args(cfg, geometry):
    return {'geometry': geometry, 'crs': cfg['crs'],
            'crsTransform': cfg['window_transform'], 'maxPixels': 100000000,
            'tileScale': 4, 'bestEffort': False}

# Test a dict of ee.Dictionary for 64 tiles of pre_img
tile_dicts = {}
for i in range(8):
    for j in range(8):
        tid = 8 * i + j
        geom = region(cfg, i * 512, j * 512, 512)
        h = pre_img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                                 **reduction_args(cfg, geom))
        c = pre_img.reduceRegion(reducer=ee.Reducer.count().unweighted(),
                                 **reduction_args(cfg, geom))
        tile_dicts[str(tid)] = ee.Dictionary({'hist': h.get('VV'), 'count': c.get('VV')})

res = ee.Dictionary(tile_dicts).getInfo()
print("Got 64 tiles! tile 0 count:", res['0']['count'], "tile 35 count:", res['35']['count'])
