import ee
r = ee.Reducer.count()
h = ee.Reducer.fixedHistogram(-40, 10, 256, False)
print(r)
print(h)
print(h.unweighted())
comb = r.unweighted().combine(h.unweighted(), sharedInputs=True)
print(comb)
print(comb.serialize())