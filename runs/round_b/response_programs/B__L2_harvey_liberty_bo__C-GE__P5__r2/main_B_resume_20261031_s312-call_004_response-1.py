import ee

tr = [10, 0, 95930, 0, -10, 829380]
crs = "EPSG:5070"
county_raw = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_liberty_county_10m").select("b1")
county = county_raw.updateMask(county_raw.eq(1)).rename("county")
pre_img = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)

comb_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().combine(
    reducer2=ee.Reducer.count().unweighted(), sharedInputs=True
)

all_res = {}
for i in range(8):
    row_dict = {}
    for j in range(8):
        row = 512 * i
        col = 512 * j
        left = tr[2] + col * 10
        top = tr[5] - row * 10
        geom = ee.Geometry.Rectangle([left, top - 512 * 10, left + 512 * 10, top], proj=ee.Projection(crs), geodesic=False)
        row_dict[str(8 * i + j)] = pre_img.reduceRegion(
            reducer=comb_reducer,
            geometry=geom,
            crs=crs,
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        )
    all_res.update(ee.Dictionary(row_dict).getInfo())

print("Got tiles:", len(all_res))
print("Tile 0 count:", all_res["0"].get("VV_count"))
print("Tile 27 count:", all_res["27"].get("VV_count"))
