import ee
ee.Initialize(project='YOUR_EE_PROJECT')
cid = 'projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample'
raw = ee.Image(cid).select('b1')
county = raw.updateMask(raw.eq(1))
pre = ee.Image('COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566').select('VV')
img = pre.updateMask(county)
# small 512x512 block at the window origin
rect = ee.Geometry.Rectangle([49850, 783300, 54970, 788420], proj=ee.Projection('EPSG:5070'), geodesic=False)
res = img.reduceRegion(reducer=ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(),
                       geometry=rect, crs='EPSG:5070', crsTransform=[10, 0, 49850, 0, -10, 788420],
                       maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
rows = res.get('VV')
print('res type', type(res), list(res.keys()))
print('rows type', type(rows), len(rows) if rows is not None else None)
if rows:
    print('first3', rows[:3])
    print('last2', rows[-2:])
    print('total', sum(c for _, c in rows))
wc = ee.ImageCollection('JRC/GSW1_4/YearlyHistory').filter(ee.Filter.eq('year', 2016)).first().select('waterClass')
obs = ee.Image('JRC/GSW1_4/Metadata').select('valid_obs')
known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
         .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
perm = wc.eq(3).unmask(0)
stats = known.addBands(perm, names=['perm']).reduceRegion(reducer=ee.Reducer.sum(), geometry=rect,
        crs='EPSG:5070', crsTransform=[10, 0, 49850, 0, -10, 788420],
        maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
cnt = county.reduceRegion(reducer=ee.Reducer.sum(), geometry=rect, crs='EPSG:5070',
        crsTransform=[10, 0, 49850, 0, -10, 788420], maxPixels=100000000, tileScale=4,
        bestEffort=False).getInfo()
print('block known/perm sums', stats, 'county pixels', cnt)