import ee, json
ee.Initialize(project='YOUR_EE_PROJECT')
crs = 'EPSG:5070'
ct = [10, 0, 95930, 0, -10, 829380]

def rect(i, j, ts=512):
    left = 95930 + 10 * ts * j
    top = 829380 - 10 * ts * i
    return ee.Geometry.Rectangle([left, top - 10 * ts, left + 10 * ts, top],
                                 proj=ee.Projection(crs), geodesic=False)

def args(g):
    return {'geometry': g, 'crs': crs, 'crsTransform': ct,
            'maxPixels': 100000000, 'tileScale': 4, 'bestEffort': False}

county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
vv = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
g = rect(3, 3)
h = vv.reduceRegion(ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), **args(g)).getInfo()
pairs = h.get('VV')
s = vv.multiply(0).add(1).rename('valid').reduceRegion(ee.Reducer.sum().unweighted(), **args(g)).getInfo()
mt = ee.Image.constant(0).updateMask(ee.Image.constant(0)).mask().Not().rename('m').reduceRegion(ee.Reducer.mean(), **args(rect(0, 0, 64))).getInfo()
out = {
    'hist_keys': sorted(h.keys()),
    'n_pairs': None if pairs is None else len(pairs),
    'first3': None if pairs is None else pairs[:3],
    'last2': None if pairs is None else pairs[-2:],
    'hist_total': None if pairs is None else sum(c for _, c in pairs),
    'sum_result': s,
    'mask_result': mt,
}
print(json.dumps(out))
