import ee

task = {
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 95930, 0, -10, 829380],
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m",
  "county_asset_band": "b1",
}

raw_county = ee.Image(task['county_asset_id']).select(task['county_asset_band'])
county = raw_county.updateMask(raw_county.eq(1)).rename('county')
pre_img = ee.Image(task['pre_id']).select('VV').toDouble().updateMask(county)

tr = task['window_transform']
reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

exprs = []
for i in range(8):
    for j in range(8):
        row = 512 * i
        col = 512 * j
        left = tr[2] + col * tr[0]
        top = tr[5] + row * tr[4]
        right = left + 512 * tr[0]
        bottom = top + 512 * tr[4]
        geom = ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(task['crs']), geodesic=False)
        exprs.append(pre_img.reduceRegion(
            reducer=reducer,
            geometry=geom,
            crs=task['crs'],
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        ))

res = ee.List(exprs).getInfo()
print("Got", len(res), "tiles. Tile 0:", res[0].get('VV_count'), "Tile 35:", res[35].get('VV_count'))
