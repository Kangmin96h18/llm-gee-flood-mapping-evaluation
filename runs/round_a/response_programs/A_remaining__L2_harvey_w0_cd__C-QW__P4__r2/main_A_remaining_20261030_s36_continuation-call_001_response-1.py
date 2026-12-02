import ee, json, math
try:
    ee.Initialize(project="YOUR_EE_PROJECT")
    print("init ok")
except Exception as e:
    print("init err:", type(e).__name__, str(e)[:200])

cid = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"
county = ee.Image(cid).select("b1")
info = county.getInfo()
print("bands", info["bands"][0]["id"], info["bands"][0]["data_type"], info["bands"][0].get("dimensions"), info["bands"][0].get("crs"), info["bands"][0].get("crs_transform"))

small = ee.Geometry.Rectangle([49850, 788420-200, 49850+200, 788420], proj=ee.Projection("EPSG:5070"), geodesic=False)
r = county.reduceRegion(reducer=ee.Reducer.count().add(ee.Reducer.sum()).add(ee.Reducer.sumSquares()), geometry=small, crs="EPSG:5070", crsTransform=[10,0,49850,0,-10,788420], maxPixels=1000000, tileScale=4, bestEffort=False)
print("small keys", r.getInfo())
