import ee, json

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
county_id = "projects/YOUR_EE_PROJECT"
county_id = "projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m"
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
post_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF"

raw_county = ee.Image(county_id).select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")
pre_img = ee.Image(pre_id).select("VV").toDouble().updateMask(county).rename("pre")
post_img = ee.Image(post_id).select("VV").toDouble().updateMask(county).rename("post")
both_img = pre_img.addBands(post_img)

comb_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

dicts = []
for i in range(8):
    for j in range(8):
        left = tr[2] + (j * 512) * tr[0]
        top = tr[5] + (i * 512) * tr[4]
        geom = ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)
        d = both_img.reduceRegion(
            reducer=comb_reducer,
            geometry=geom,
            crs=crs,
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
        dicts.append(d)

all_res = ee.List(dicts).getInfo()
print("Got", len(all_res), "tiles")
print("Tile 0:", {k: (len(v) if isinstance(v, list) else v) for k, v in all_res[0].items()})
print("Tile 27:", {k: (len(v) if isinstance(v, list) else v) for k, v in all_res[27].items()})
