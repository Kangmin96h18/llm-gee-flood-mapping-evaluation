
import ee, json
ee.Initialize(project='YOUR_EE_PROJECT')
tr=[10,0,95930,0,-10,829380]; W=4096; H=4096
x0=tr[2]; y0=tr[5]; x1=x0+tr[0]*W; y1=y0+tr[4]*H
rect=ee.Geometry.Rectangle([min(x0,x1),min(y0,y1),max(x0,x1),max(y0,y1)],proj=ee.Projection('EPSG:5070'),geodesic=False)
raw=ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county=raw.updateMask(raw.eq(1))
pre=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
d=post.subtract(pre).updateMask(county.mask())
bands=ee.Image.cat([d.rename('d'), d.multiply(d).rename('d2')])
res=bands.reduceRegion(reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True),
                       geometry=rect, crs='EPSG:5070', crsTransform=tr,
                       maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(json.dumps(res))
