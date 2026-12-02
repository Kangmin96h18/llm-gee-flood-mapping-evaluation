import ee
county_raw = ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county = county_raw.updateMask(county_raw.eq(1))
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble().updateMask(county)
region = ee.Geometry.Rectangle([95930.0, 829380.0-5120.0, 95930.0+5120.0, 829380.0], proj=ee.Projection('EPSG:5070'), geodesic=False)
res = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40,10,256,False).unweighted(), geometry=region, crs='EPSG:5070', crsTransform=[10.0,0.0,95930.0,0.0,-10.0,829380.0], maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
raw = res.get('VV')
print('type', type(raw).__name__, 'n', len(raw) if raw is not None else None)
print('head', raw[:5] if raw else raw)
if raw:
    fr = [(p[0]+40)*256/50 for p in raw[:8]]
    print('bin positions (near integers => left edges):', [round(x,6) for x in fr])
    print('total count', sum(p[1] for p in raw), 'count types', sorted(set(type(p[1]).__name__ for p in raw)), 'left types', sorted(set(type(p[0]).__name__ for p in raw)))
