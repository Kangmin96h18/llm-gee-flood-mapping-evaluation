import ee, json
ee.Initialize(project='YOUR_EE_PROJECT')
rect = ee.Geometry.Rectangle([49850.0, 747460.0, 90810.0, 788420.0], proj=ee.Projection('EPSG:5070'), geodesic=False)
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
res = img.reduceRegion(reducer=red, geometry=rect, crs='EPSG:5070',
                       crsTransform=[10, 0, 49850, 0, -10, 788420],
                       maxPixels=100000000, tileScale=4, bestEffort=False)
out = {'type': type(res).__name__}
if isinstance(res, dict):
    out['keys'] = sorted(res.keys())
    h = res.get('histogram')
    out['hist_type'] = type(h).__name__
    if isinstance(h, (list, tuple)):
        out['len'] = len(h)
        out['first3'] = h[:3]
        out['elem_types'] = sorted({type(v).__name__ for v in h})
        out['sum'] = sum(h)
        out['nonzero_bins'] = sum(1 for v in h if v and v > 0)
print(json.dumps(out))
