import ee, json

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
county_id = "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m"
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"

raw_county = ee.Image(county_id).select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")
pre_img = ee.Image(pre_id).select("VV").toDouble().updateMask(county)

comb_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

t_id = 27
i, j = divmod(t_id, 8)
left = tr[2] + (j * 512) * tr[0]
top = tr[5] + (i * 512) * tr[4]
geom27 = ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)
res_single = pre_img.reduceRegion(
    reducer=comb_reducer,
    geometry=geom27,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()

print("Keys:", res_single.keys())
print("Count:", res_single.get("VV_count"))
print("Hist len:", len(res_single.get("VV_histogram") or []))
