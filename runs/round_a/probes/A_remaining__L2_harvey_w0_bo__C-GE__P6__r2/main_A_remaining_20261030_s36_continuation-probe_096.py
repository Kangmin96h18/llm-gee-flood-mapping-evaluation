import ee, json

cfg = {
  "crs": "EPSG:5070",
  "window_transform": [10, 0, 49850, 0, -10, 788420],
  "width": 4096,
  "height": 4096,
  "pre_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566",
  "post_id": "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF",
  "county_asset_id": "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample",
}
county = ee.Image(cfg["county_asset_id"]).select("b1")
img = ee.Image(cfg["pre_id"]).select("VV").toDouble().updateMask(county)
valid_img = img.multiply(0).add(1).rename("valid")

def region(row, col, size=512):
    tr = cfg["window_transform"]
    left, top = tr[2] + col * 10, tr[5] - row * 10
    return ee.Geometry.Rectangle([left, top - size * 10, left + size * 10, top],
                                 proj=ee.Projection(cfg["crs"]), geodesic=False)

r_args = {'crs': cfg['crs'], 'crsTransform': cfg['window_transform'], 'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}
hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
sum_red = ee.Reducer.sum().unweighted()

tiles_ee = ee.List([
    ee.Dictionary({
        'h': img.reduceRegion(reducer=hist_red, geometry=region(r, c, 512), **r_args).get('VV'),
        'v': valid_img.reduceRegion(reducer=sum_red, geometry=region(r, c, 512), **r_args).get('valid')
    })
    for r in range(0, 4096, 512)
    for c in range(0, 4096, 512)
])
res = tiles_ee.getInfo()
print("Total tiles:", len(res), "v0:", res[0]['v'], "v30:", res[30]['v'])
