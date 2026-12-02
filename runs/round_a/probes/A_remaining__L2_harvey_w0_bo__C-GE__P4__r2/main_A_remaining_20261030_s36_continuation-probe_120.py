import ee

crs = "EPSG:5070"
transform = [10, 0, 49850, 0, -10, 788420]
county = ee.Image("projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample").select("b1")
pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").updateMask(county)

comb_img = pre.rename("pre").addBands(post.rename("post"))

reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    ee.Reducer.count().unweighted(), sharedInputs=True
)

proj = ee.Projection(crs)
a, b, c, d, e, f = transform

rects = [
    comb_img.reduceRegion(
        reducer=reducer,
        geometry=ee.Geometry.Rectangle(
            [
                min(c + a * (512 * j), c + a * (512 * (j + 1))),
                min(f + e * (512 * i), f + e * (512 * (i + 1))),
                max(c + a * (512 * j), c + a * (512 * (j + 1))),
                max(f + e * (512 * i), f + e * (512 * (i + 1))),
            ],
            proj=proj,
            geodesic=False,
        ),
        crs=crs,
        crsTransform=transform,
        maxPixels=100000000,
        tileScale=4,
        bestEffort=False,
    )
    for i in range(8)
    for j in range(8)
]

batches = [ee.List(rects[k:k+8]).getInfo() for k in range(0, 64, 8)]
print("All 8 batches of 8 completed! Total tiles:", sum(len(b) for b in batches))
print("Tile 0 pre_count:", batches[0][0]["pre_count"], "post_count:", batches[0][0]["post_count"])
print("Tile 0 pre_hist len:", len(batches[0][0]["pre_histogram"]))
