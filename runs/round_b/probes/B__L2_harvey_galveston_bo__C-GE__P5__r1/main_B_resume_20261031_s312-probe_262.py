import ee

county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county.updateMask(county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]

hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
cnt_red = ee.Reducer.count().unweighted()
comb_red = hist_red.combine(cnt_red, sharedInputs=True)

res = [
    pre.reduceRegion(
        reducer=comb_red,
        geometry=ee.Geometry.Rectangle(
            [tr[2] + (512 * j) * 10, tr[5] - (512 * i + 512) * 10, tr[2] + (512 * j + 512) * 10, tr[5] - (512 * i) * 10],
            proj=ee.Projection(crs),
            geodesic=False
        ),
        crs=crs,
        crsTransform=tr,
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False
    ).getInfo()
    for i in range(4, 6) for j in range(8)
]
print("16 sequential done, sample:", res[3].get("VV_count"), len(res[3].get("VV_histogram") or []))
