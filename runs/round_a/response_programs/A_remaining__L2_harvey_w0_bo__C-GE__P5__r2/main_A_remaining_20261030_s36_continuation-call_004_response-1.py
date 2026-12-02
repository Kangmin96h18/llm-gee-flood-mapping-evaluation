import ee, time

crs = "EPSG:5070"
tr = [10, 0, 49850, 0, -10, 788420]
pre_id = "COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566"
county_id = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"

county = ee.Image(county_id).select("b1")
pre = ee.Image(pre_id).select("VV").toDouble().updateMask(county)

def tile_rect(i, j):
    row = 512 * i
    col = 512 * j
    left = tr[2] + col * tr[0]
    top = tr[5] + row * tr[4]
    right = left + 512 * tr[0]
    bottom = top + 512 * tr[4]
    return ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(crs), geodesic=False)

hist_reducer = ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted()
count_reducer = ee.Reducer.count().unweighted()
combined = hist_reducer.combine(count_reducer, sharedInputs=True)

t0 = time.time()
feats = [ee.Feature(tile_rect(i, j), {'tile_id': 8*i + j}) for i in range(8) for j in range(8)]
fc_res = pre.reduceRegions(
    collection=ee.FeatureCollection(feats),
    reducer=combined,
    crs=crs,
    crsTransform=tr,
    tileScale=4
).getInfo()
t1 = time.time()
print("reduceRegions time:", round(t1 - t0, 2), "len:", len(fc_res['features']))

# Compare one non-empty tile with reduceRegion
for f in fc_res['features']:
    props = f['properties']
    if props.get('count', 0) > 0:
        tid = props['tile_id']
        i, j = divmod(tid, 8)
        rr = pre.reduceRegion(
            reducer=combined,
            geometry=tile_rect(i, j),
            crs=crs,
            crsTransform=tr,
            maxPixels=100000000,
            tileScale=4,
            bestEffort=False
        ).getInfo()
        print("Tile", tid, "count match:", props['count'] == rr['VV_count'], "hist match:", props['histogram'] == rr['VV_histogram'])
        break
