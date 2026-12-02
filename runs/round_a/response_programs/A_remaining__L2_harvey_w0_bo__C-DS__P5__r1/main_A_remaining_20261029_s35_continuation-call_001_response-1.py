import ee
print([n for n in dir(ee.Reducer) if 'fixed' in n.lower() or n=='count'])
r = ee.Reducer.count().unweighted()
print(type(r))
comb = r.combine(ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted(), sharedInputs=True).setOutputs(['valid','hist'])
print(comb)
print(comb.getOutputs())