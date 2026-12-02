import ee
r = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
print(r.getOutputs().getInfo())
