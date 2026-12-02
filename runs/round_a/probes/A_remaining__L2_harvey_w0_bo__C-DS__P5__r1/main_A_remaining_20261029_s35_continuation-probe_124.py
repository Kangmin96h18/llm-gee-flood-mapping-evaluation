import ee
r = ee.Reducer.count()
h = ee.Reducer.fixedHistogram(-40, 10, 256, False)
comb = r.unweighted().combine(h.unweighted(), sharedInputs=True)
print('ok', comb)