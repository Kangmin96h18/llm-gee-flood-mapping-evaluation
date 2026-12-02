import ee, json
rect = ee.Geometry.Rectangle([49850.0, 747460.0, 90810.0, 788420.0], proj=ee.Projection('EPSG:5070'), geodesic=False)
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
res = img.reduceRegion(reducer=red, geometry=rect, crs='EPSG:5070',
                       crsTransform=[10, 0, 49850, 0, -10, 788420],
                       maxPixels=100000000, tileScale=4, bestEffort=False)
keys = sorted(res.keys())
print(json.dumps({'keys': keys}))
try:
    h = res['histogram']
    print(json.dumps({'len': len(h), 'head': h[:5], 'sum': sum(h), 'nonzero': sum(1 for v in h if v > 0)}))
except Exception as exc:
    print('ERR', repr(exc))
