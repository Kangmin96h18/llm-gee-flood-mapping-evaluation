import ee, json, math

class CDResult(dict):
    _fields = ("status", "mean", "std", "threshold")
    def __iter__(self):
        for f in self._fields:
            yield self[f]
    def __getitem__(self, key):
        if isinstance(key, int) and not isinstance(key, bool):
            return self[self._fields[key]]
        return super().__getitem__(key)

r = CDResult(status="OK", mean=1.0, std=2.0, threshold=-2.0)
a, b, c, d = r
print("unpack:", a, b, c, d)
print("index:", r[0], r[3], r["status"], r["threshold"])
print("eq dict:", r == {"status": "OK", "mean": 1.0, "std": 2.0, "threshold": -2.0})
print("unpack kwargs:", {**r})

crs = "EPSG:5070"
tr = [10, 0, 95930, 0, -10, 829380]
w, h = 4096, 4096
rect = ee.Geometry.Rectangle([tr[2], tr[5] - h * 10, tr[2] + w * 10, tr[5]], proj=ee.Projection(crs), geodesic=False)
raw_county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble()
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble()
diff = post.subtract(pre).updateMask(county).rename("D")
diff2 = diff.multiply(diff).rename("D2")
combined = ee.Image.cat([diff.rename("n"), diff.rename("sum_d"), diff2.rename("sum_d2")])
reducer = (ee.Reducer.count().unweighted()
           .combine(ee.Reducer.sum().unweighted(), sharedInputs=False)
           .combine(ee.Reducer.sum().unweighted(), sharedInputs=False))
stats = combined.reduceRegion(
    reducer=reducer,
    geometry=rect,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print("stats:", stats)
