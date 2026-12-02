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

# Test two ways of getting valid_pixels and histogram:
# Way 1: cat(valid, VV) with reduceRegion OR two bands / combined reducer
pair = ee.Image.cat(pre_img.multiply(0).add(1).rename('valid'), pre_img.rename('VV'))

g = region(cfg, 4*512, 3*512, 512)
args = {'geometry': g, 'crs': cfg['crs'], 'crsTransform': cfg['window_transform'],
        'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}

h = pre_img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), **args).getInfo()
c1 = pre_img.reduceRegion(reducer=ee.Reducer.count().unweighted(), **args).getInfo()
c2 = pre_img.multiply(0).add(1).rename('valid').reduceRegion(reducer=ee.Reducer.sum().unweighted(), **args).getInfo()
print("c1:", c1, "c2:", c2, "hist_len:", len(h.get('VV') or []))
