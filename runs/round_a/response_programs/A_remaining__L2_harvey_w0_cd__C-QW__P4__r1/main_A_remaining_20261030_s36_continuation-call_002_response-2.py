
import ee
img = (ee.Image.constant(1.0).rename("n")
       .addBands(ee.Image.constant(2.5).rename("d"))
       .addBands(ee.Image.constant(6.25).rename("d2")))
img = img.updateMask(ee.Image.constant(1).selfMask())
red = ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True)
geom = ee.Geometry.Rectangle([49850, 747460, 50050, 747660], proj=ee.Projection("EPSG:5070"), geodesic=False)
try:
    out = img.reduceRegion(reducer=red, geometry=geom, crs="EPSG:5070",
                           crsTransform=[10, 0, 49850, 0, -10, 788420],
                           bestEffort=False, maxPixels=100000000, tileScale=4)
    print(out.getInfo())
except Exception as e:
    print("ERR", type(e).__name__, str(e)[:300])
