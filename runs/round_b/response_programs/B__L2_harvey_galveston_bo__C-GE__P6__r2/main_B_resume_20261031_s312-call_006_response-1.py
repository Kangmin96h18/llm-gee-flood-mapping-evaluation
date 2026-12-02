county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)
post_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble().updateMask(county)

tr = [10, 0, 70330, 0, -10, 721860]
crs = "EPSG:5070"
comb = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

def get_tiles(img):
    res_all = []
    for row_idx in range(8):
        dicts = [
            img.reduceRegion(
                reducer=comb,
                geometry=ee.Geometry.Rectangle(
                    [tr[2] + col_idx * 5120, tr[5] - row_idx * 5120 - 5120, tr[2] + col_idx * 5120 + 5120, tr[5] - row_idx * 5120],
                    proj=ee.Projection(crs),
                    geodesic=False
                ),
                crs=crs,
                crsTransform=tr,
                maxPixels=100000000,
                tileScale=4,
                bestEffort=False
            )
            for col_idx in range(8)
        ]
        res_all = res_all + ee.List(dicts).getInfo()
    return res_all

pre_res = get_tiles(pre_img)
post_res = get_tiles(post_img)
print("pre len:", len(pre_res), "post len:", len(post_res))
print("pre valid sum:", sum(int(r.get("VV_count") or 0) for r in pre_res))
print("post valid sum:", sum(int(r.get("VV_count") or 0) for r in post_res))
