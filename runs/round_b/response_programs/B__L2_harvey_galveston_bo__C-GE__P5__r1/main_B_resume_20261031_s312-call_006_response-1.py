import ee

county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = county.updateMask(county.eq(1)).rename("county")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble().updateMask(county)

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]

hist_red = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
cnt_red = ee.Reducer.count().unweighted()
comb_red = hist_red.combine(cnt_red, sharedInputs=True)

# Verify tile (4, 3) combined vs separate
g43 = ee.Geometry.Rectangle(
    [tr[2] + (512 * 3) * 10, tr[5] - (512 * 4 + 512) * 10, tr[2] + (512 * 3 + 512) * 10, tr[5] - (512 * 4) * 10],
    proj=ee.Projection(crs),
    geodesic=False
)
c_res = pre.reduceRegion(reducer=comb_red, geometry=g43, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
h_res = pre.reduceRegion(reducer=hist_red, geometry=g43, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
n_res = pre.reduceRegion(reducer=cnt_red, geometry=g43, crs=crs, crsTransform=tr, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
print("exact match:", c_res["VV_histogram"] == h_res["VV"], c_res["VV_count"] == n_res["VV"])

pre_tiles = [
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
    for i in range(8) for j in range(8)
]
post_tiles = [
    post.reduceRegion(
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
    for i in range(8) for j in range(8)
]
print("both 64 tiles done! pre[0]:", pre_tiles[0].get("VV_count"), "post[0]:", post_tiles[0].get("VV_count"))
