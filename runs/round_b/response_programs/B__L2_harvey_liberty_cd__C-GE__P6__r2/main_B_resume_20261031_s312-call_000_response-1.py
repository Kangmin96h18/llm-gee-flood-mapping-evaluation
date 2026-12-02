import ee, json
ee.Initialize(project="YOUR_EE_PROJECT")
r = ee.Reducer.count().unweighted().combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
print(r.getOutputs().getInfo())
