import ee, json
crs='EPSG:5070'; tr=[10,0,49850,0,-10,788420]
county = ee.Image('projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample').select('b1')
print('max', county.reduceRegion(ee.Reducer.max(), ee.Geometry.Rectangle([[49850,783300-40960+40960,49850+40960,788420]], proj=ee.Projection(crs), geodesic=False), crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo())
print('count whole', county.reduceRegion(ee.Reducer.count(), ee.Geometry.Rectangle([[49850,788420-40960],[49850+40960,788420]], proj=ee.Projection(crs), geodesic=False), crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo())
print('bounds', county.geometry().bounds().getInfo())
