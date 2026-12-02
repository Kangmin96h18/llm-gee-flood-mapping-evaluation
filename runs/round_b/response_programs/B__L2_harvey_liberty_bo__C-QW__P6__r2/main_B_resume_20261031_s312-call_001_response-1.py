import ee, json, time
t0 = time.time()
try:
    ee.Initialize(project='YOUR_EE_PROJECT')
    print('init ok', time.time()-t0)
except Exception as ex:
    print('init fail', repr(ex))

img = ee.Image.constant(-15.0).rename('VV')
valid = ee.Image.constant(1.0).rename('valid')
two = ee.Image.cat([img, valid])
geom = ee.Geometry.Rectangle([0, 0, 100, 100], proj=ee.Projection('EPSG:5070'), geodesic=False)
kw = dict(geometry=geom, crs='EPSG:5070', crsTransform=[10,0,0,0,-10,100], maxPixels=100000000, tileScale=4, bestEffort=False)
r = ee.Reducer.fixedHistogram(-40, 10, 8, False).unweighted()
try:
    print('two-band:', json.dumps(two.reduceRegion(reducer=r, **kw).getInfo()))
except Exception as ex:
    print('two-band fail', repr(ex))
try:
    rc = r.combine(ee.Reducer.count(), 'c_', False)
    print('combined result:', json.dumps(img.reduceRegion(reducer=rc, **kw).getInfo()))
except Exception as ex:
    print('combined fail', repr(ex))

try:
    county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
    county = county_raw.updateMask(county_raw.eq(1))
    vv = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').updateMask(county)
    rect = ee.Geometry.Rectangle([95930, 829380-5120, 95930+5120, 829380], proj=ee.Projection('EPSG:5070'), geodesic=False)
    kw2 = dict(geometry=rect, crs='EPSG:5070', crsTransform=[10,0,95930,0,-10,829380], maxPixels=100000000, tileScale=4, bestEffort=False)
    t1 = time.time()
    res = vv.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(), **kw2).getInfo()
    print('real hist time', time.time()-t1, 'keys', list(res.keys()) if res else None)
    vvh = res.get('VV')
    print('n pairs', len(vvh) if vvh else vvh)
    t2 = time.time()
    cres = vv.reduceRegion(reducer=ee.Reducer.count(), **kw2).getInfo()
    print('real count', cres, 'time', time.time()-t2)
except Exception as ex:
    print('real fail', repr(ex))
print('total', time.time()-t0)
