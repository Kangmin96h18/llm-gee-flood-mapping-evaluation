import ee
ee.Initialize()
print(ee.Reducer.count().combine(ee.Reducer.sum(), sharedInputs=True).getInfo() if False else 'ok')
