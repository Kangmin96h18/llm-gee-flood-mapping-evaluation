
import ee, json, math
tr=[10,0,95930,0,-10,829380]; W=4096; H=4096
x0=tr[2]; y0=tr[5]; x1=x0+tr[0]*W; y1=y0+tr[4]*H
rect=ee.Geometry.Rectangle([min(x0,x1),min(y0,y1),max(x0,x1),max(y0,y1)],proj=ee.Projection('EPSG:5070'),geodesic=False)
raw=ee.Image('projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m').select('b1')
county=raw.updateMask(raw.eq(1))
pre=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV').toDouble()
post=ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF').select('VV').toDouble()
d=post.subtract(pre).updateMask(county.mask())
n=10691525; sum_d=10427847.895878976; sum_d2=106060004.64405525
mean=sum_d/n; var=sum_d2/n-mean*mean; std=math.sqrt(max(var,0.0)); T=mean-1.5*std
wc=ee.ImageCollection('JRC/GSW1_4/YearlyHistory').filter(ee.Filter.eq('year',2016)).first().select('waterClass')
obs=ee.Image('JRC/GSW1_4/Metadata').select('valid_obs')
known=(wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3))).unmask(0).Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
permanent=wc.eq(3).unmask(0)
valid=county.mask().And(pre.mask()).And(post.mask()).And(known)
flood=d.lt(T).And(permanent.Not()).updateMask(valid)
bands=ee.Image.cat([flood.eq(0).rename('c0'), flood.eq(1).rename('c1'), county.mask().rename('inside')])
res=bands.reduceRegion(reducer=ee.Reducer.sum().unweighted(), geometry=rect, crs='EPSG:5070',
                       crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
res2=bands.reduceRegion(reducer=ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True), geometry=rect, crs='EPSG:5070',
                       crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print(json.dumps({'T':T,'mean':mean,'std':std,'sums':res,'counts':res2}))
