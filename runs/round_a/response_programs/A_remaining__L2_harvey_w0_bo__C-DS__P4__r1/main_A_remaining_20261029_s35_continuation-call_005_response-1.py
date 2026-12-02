import ee, json
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
rect = ee.Geometry.Rectangle([49850, 783300, 54970, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
red = ee.Reducer.fixedHistogram(-40.0,10.0,256,False).unweighted().combine(ee.Reducer.count(), sharedInputs=True)
d = img.reduceRegion(red, rect, crs='EPSG:5070', crsTransform=[10,0,49850,0,-10,788420], maxPixels=100000000, tileScale=4, bestEffort=False)
info = d.getInfo()
print(type(info), list(info.keys()) if isinstance(info, dict) else info)
k = list(info.keys())
for kk in k:
    v = info[kk]
    print(kk, type(v), (len(v) if isinstance(v,list) else v))
    if isinstance(v, list):
        print(json.dumps(v[:3]))
