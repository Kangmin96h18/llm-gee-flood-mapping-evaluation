import ee
ee.Initialize(project='YOUR_EE_PROJECT')

# 1) geometry construction forms
for coords in ([[0, 0], [0, 10], [10, 10], [10, 0]], [0, 0, 10, 10]):
    try:
        g = ee.Geometry.Rectangle(coords, proj=ee.Projection('EPSG:5070'), geodesic=False)
        print("ok", coords, g.isValid())
    except Exception as exc:
        print("fail", coords, repr(exc))

# 2) updateMask semantics
img = ee.Image.constant(5)
cond = ee.Image.constant(0)
print(img.updateMask(cond).reduceRegion(ee.Reducer.count(), ee.Geometry.Rectangle([0, 0, 10, 10]), 100).getInfo())
