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
both_valid = pre.mask().gt(0).And(post.mask().gt(0))
valid_mask = county.mask().gt(0).And(both_valid).And(known.gt(0))

threshold = 2.4522739234157305 - 1.5 * 4.101134347936785
flood = d.lt(threshold).where(permanent.eq(1), 0).updateMask(valid_mask)

encoded = (ee.Image(2)
           .where(flood.mask().gt(0).And(flood.unmask(0).eq(0)), 0)
           .where(flood.mask().gt(0).And(flood.unmask(0).eq(1)), 1)
           .where(county.unmask(0).eq(0), 255)
           .toUint8())

hist = encoded.reduceRegion(
    reducer=ee.Reducer.frequencyHistogram().unweighted(),
    geometry=geom,
    crs=crs,
    crsTransform=tr,
    maxPixels=100000000,
    tileScale=4,
    bestEffort=False
).getInfo()
print(json.dumps(hist))
