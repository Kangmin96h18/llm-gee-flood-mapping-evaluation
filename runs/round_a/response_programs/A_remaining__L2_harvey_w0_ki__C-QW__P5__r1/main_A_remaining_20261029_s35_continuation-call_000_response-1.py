import ee, json
try:
    ee.Number(1).getInfo()
except Exception:
    ee.Initialize(project='YOUR_EE_PROJECT')

rect = ee.Geometry.Rectangle([49850+1000, 788420-1000-200, 49850+1200, 788420-1000],
                             proj=ee.Projection('EPSG:5070'), geodesic=False)
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
county = county.updateMask(county.eq(1))
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
res = img.reduceRegion(reducer=r, geometry=rect, crs='EPSG:5070',
                       crsTransform=[10, 0, 49850, 0, -10, 788420],
                       maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print('keys', type(res), list(res.keys()))
v = res.get('VV')
print('len', None if v is None else len(v))
if v:
    print('first6', json.dumps(v[:6]))
    print('last3', json.dumps(v[-3:]))
    print('types', type(v[0]), type(v[0][0]), type(v[0][1]))
    print('sum', sum(x[1] for x in v))
