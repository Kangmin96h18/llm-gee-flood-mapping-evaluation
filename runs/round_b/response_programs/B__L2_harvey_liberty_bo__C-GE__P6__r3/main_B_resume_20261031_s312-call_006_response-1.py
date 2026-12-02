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

both = ee.Image.cat(pre_img.rename('pre'), post_img.rename('post'))
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

out = {}
for i in range(8):
    for j in range(8):
        r = both.reduceRegion(reducer=reducer, **reduction_args(cfg, region(cfg, i*512, j*512, 512))).getInfo()
        out[8*i+j] = (r.get('pre_count'), r.get('post_count'), len(r.get('pre_histogram') or []), len(r.get('post_histogram') or []))
print("Done 64 tiles! Sample:", out[0], out[20], out[35], out[63])
