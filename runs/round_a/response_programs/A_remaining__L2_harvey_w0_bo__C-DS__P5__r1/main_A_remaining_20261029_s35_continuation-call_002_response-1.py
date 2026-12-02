import ee
print([n for n in dir(ee.Reducer) if not n.startswith('_')])
print([n for n in dir(ee) if not n.startswith('_')][:80])