import ee, json, math

rect = ee.Geometry.Rectangle([49850.0, 788420.0 - 4096*10, 49850.0 + 4096*10, 788420.0],
                             proj=ee.Projection('EPSG:5070'), geodesic=False)
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
county = county.updateMask(county.eq(1))
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
r = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
res = img.reduceRegion(reducer=r, geometry=rect, crs='EPSG:5070',
                       crsTransform=[10, 0, 49850, 0, -10, 788420],
                       maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
v = res.get('VV')
print('is_none', v is None)
counts = [0]*256
if v:
    print('len', len(v), 'repr0', repr(v[0]))
    for left, c in v:
        counts[int(round((left + 40) * 256 / 50))] = c
print('sum', sum(counts))
print('counts', json.dumps(counts))
