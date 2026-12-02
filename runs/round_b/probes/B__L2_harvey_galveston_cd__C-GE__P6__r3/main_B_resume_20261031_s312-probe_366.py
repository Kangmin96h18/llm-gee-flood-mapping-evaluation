import ee
import json

crs = "EPSG:5070"
tr = [10, 0, 70330, 0, -10, 721860]
width = 4096
height = 4096
left = tr[2]
top = tr[5]
right = left + width * tr[0]
bottom = top + height * tr[4]
geom = ee.Geometry.Rectangle([left, bottom, right, top], proj=ee.Projection(crs), geodesic=False)

raw_county = ee.Image("projects/YOUR_EE_PROJECT/assets/s24_20261027_harvey_galveston_county_10m").select("b1")
county = raw_county.updateMask(raw_county.eq(1)).rename("county")
wc = ee.ImageCollection("JRC/GSW1_4/YearlyHistory").filter(ee.Filter.eq("year", 2016)).first().select("waterClass")
obs = ee.Image("JRC/GSW1_4/Metadata").select("valid_obs")

pre = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170818T122205_20170818T122235_006994_00C525_B566").select("VV").toDouble().updateMask(county)
post = ee.Image("COPERNICUS/S1_GRD/S1B_IW_GRDH_1SDV_20170830T122203_20170830T122232_007169_00CA2C_E7BF").select("VV").toDouble().updateMask(county)
d = post.subtract(pre).toDouble()

known = (wc.eq(1).Or(wc.eq(2)).Or(wc.eq(3)).unmask(0)
         .Or(wc.mask().Not().And(obs.gt(0)).unmask(0)))
permanent = wc.eq(3).unmask(0)

threshold = 2.4522739234157305 - 1.5 * 4.101134347936785
flood = d.lt(threshold).And(permanent.Not()).updateMask(known)

counts = ee.Image.cat(
    county.rename("county"),
    d.mask().gt(0).updateMask(county).rename("both_valid"),
    d.mask().gt(0).And(known).updateMask(county).rename("both_valid_and_known"),
    flood.mask().gt(0).updateMask(county).rename("flood_valid"),
    flood.rename("flood_ones")
).reduceRegion(
    reducer=ee.Reducer.sum().unweighted(),
    geometry=geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(counts))
