
import ee
p = ee.Projection('EPSG:5070')
img = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
valid = ee.Image.constant(1).updateMask(img.mask()).rename('valid')
stack = img.addBands(valid)
comb = ee.Reducer.fixedHistogram(-40,10,256,False).unweighted().combine(ee.Reducer.count().unweighted(), sharedInputs=False)
feats = []
tr = [10,0,49850,0,-10,788420]
for row in range(2):
    for col in range(2):
        left = tr[2] + col*512*10
        top = tr[5] - row*512*10
        g = ee.Geometry.Rectangle([left, top-5120, left+5120, top], proj=p, geodesic=False)
        feats.append(ee.Feature(g, {'idx': row*2+col}))
fc = ee.FeatureCollection(feats)
res = stack.reduceRegions(collection=fc, reducer=comb, crs='EPSG:5070', crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False)
d = res.getInfo()
print(len(d['features']))
f0 = d['features'][0]['properties']
print(sorted(f0.keys()))
print(f0['count'])
print(len(f0['histogram']) if f0.get('histogram') else f0.get('histogram'))
print([f['properties'].get('idx') for f in d['features']])
print([f['properties'].get('count') for f in d['features']])
