import ee, json, math
cid = "projects/YOUR_EE_PROJECT/assets/main_study_s12a_20261021/harris_county_parent_10m_sample"
county = ee.Image(cid).select("b1")
info = county.getInfo()
b = info["bands"][0]
print("band", b["id"], b["data_type"], b.get("dimensions"), b.get("crs"), b.get("crs_transform"))
small = ee.Geometry.Rectangle([49850, 788420-200, 49850+200, 788420], proj=ee.Projection("EPSG:5070"), geodesic=False)
r = county.reduceRegion(reducer=ee.Reducer.count().add(ee.Reducer.sum()).add(ee.Reducer.sumSquares()), geometry=small, crs="EPSG:5070", crsTransform=[10,0,49850,0,-10,788420], maxPixels=1000000, tileScale=4, bestEffort=False)
print("small", r.getInfo())
