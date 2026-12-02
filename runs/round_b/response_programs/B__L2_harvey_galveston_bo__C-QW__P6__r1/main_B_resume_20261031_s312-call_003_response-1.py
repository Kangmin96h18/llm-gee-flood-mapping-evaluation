
import ee, inspect
print(inspect.signature(ee.Image.reduceRegions))
print(inspect.signature(ee.Image.reduceRegion))
print(inspect.signature(ee.Geometry.Rectangle.__init__) if hasattr(ee.Geometry.Rectangle, '__init__') else 'n/a')
r = ee.Reducer.fixedHistogram(0,10,4,False).unweighted()
print(type(r))
print(inspect.signature(ee.Reducer.count))
