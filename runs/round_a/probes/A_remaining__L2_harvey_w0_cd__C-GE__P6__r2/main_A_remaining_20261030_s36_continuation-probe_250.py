import ee

crs = 'EPSG:5070'
tr = [10, 0, 49850, 0, -10, 788420]
width = 4096
height = 4096
left, top = tr[2], tr[5]
geom = ee.Geometry.Rectangle([left, top - height * 10, left + width * 10, top],
                             proj=ee.Projection(crs), geodesic=False)

masked_img = ee.Image(1).updateMask(ee.Image(0))
zero_img = ee.Image(0)
one_img = ee.Image(1)

and_zero = masked_img.And(zero_img).mask()
and_one = masked_img.And(one_img).mask()

pt = ee.Geometry.Point([50000, 780000], ee.Projection(crs))
print("and_zero mask:", and_zero.reduceRegion(ee.Reducer.first(), pt, 10).getInfo())
print("and_one mask:", and_one.reduceRegion(ee.Reducer.first(), pt, 10).getInfo())
