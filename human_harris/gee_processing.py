"""Harris W0：2017-08-18 与 2017-08-30，原 10 m 窗口。
GEE 中完成 Refined Lee 去斑、按各算法阈值分类和小斑块清理。
Refined Lee 来源与许可见 THIRD_PARTY_NOTICES.txt。
"""

import ee

from config import BOUNDS, COUNTY_ID, CRS, INPUT_NODATA, MIN_COMPONENT, POST_ID, PRE_ID, TRANSFORM


def projection():
    return ee.Projection(CRS, TRANSFORM)


def window():
    return ee.Geometry.Rectangle(BOUNDS, ee.Projection(CRS), False)


def refined_lee_db(db):
    grid = projection()
    db = db.select([0]).rename("VV").toDouble().reproject(grid)
    power = ee.Image(10).pow(db.divide(10)).rename("VV").reproject(grid)
    kernel3 = ee.Kernel.fixed(3, 3, [[1] * 3 for _ in range(3)], 1, 1, False)
    mean3 = power.reduceNeighborhood(ee.Reducer.mean(), kernel3)
    var3 = power.reduceNeighborhood(ee.Reducer.variance(), kernel3)
    sample_weights = [[int(r in (1, 3, 5) and c in (1, 3, 5)) for c in range(7)] for r in range(7)]
    sample = ee.Kernel.fixed(7, 7, sample_weights, 3, 3, False)
    means, variances = mean3.neighborhoodToBands(sample), var3.neighborhoodToBands(sample)
    gradients, directions = [], []
    for index, (a, b) in enumerate(((1, 7), (6, 2), (3, 5), (0, 8))):
        gradients.append(means.select(a).subtract(means.select(b)).abs())
        forward = means.select(a).subtract(means.select(4)).gt(means.select(4).subtract(means.select(b)))
        directions.append(forward.multiply(-4).add(index + 5))
    best = gradients[0]
    axis = best.multiply(0)
    for index in range(1, 4):
        axis = axis.where(gradients[index].gt(best), index)
        best = best.max(gradients[index])
    direction = directions[0]
    for index in range(1, 4):
        direction = direction.where(axis.eq(index), directions[index])
    noise = (variances.divide(means.pow(2).max(1e-20)).toArray().arraySort()
             .arraySlice(0, 0, 5).arrayReduce(ee.Reducer.mean(), [0]).arrayGet([0]))
    rect = ee.Kernel.fixed(7, 7, [[int(r >= 3)] * 7 for r in range(7)], 3, 3, False)
    diag = ee.Kernel.fixed(7, 7, [[int(c <= r) for c in range(7)] for r in range(7)], 3, 3, False)
    selected_means, selected_variances = [], []
    for rotation in range(4):
        for index, kernel in enumerate((rect.rotate(rotation), diag.rotate(rotation))):
            chosen = direction.eq(2 * rotation + index + 1)
            selected_means.append(power.reduceNeighborhood(ee.Reducer.mean(), kernel).updateMask(chosen))
            selected_variances.append(power.reduceNeighborhood(ee.Reducer.variance(), kernel).updateMask(chosen))
    local_mean = ee.ImageCollection.fromImages(selected_means).sum()
    local_var = ee.ImageCollection.fromImages(selected_variances).sum()
    signal_var = local_var.subtract(local_mean.pow(2).multiply(noise)).divide(noise.add(1)).max(0)
    weight = signal_var.divide(local_var.max(1e-20)).clamp(0, 1)
    filtered = local_mean.add(weight.multiply(power.subtract(local_mean)))
    valid = db.mask().gt(0).unmask(0, False)
    support = valid.reduceNeighborhood(ee.Reducer.sum(), ee.Kernel.square(3, "pixels", False)).eq(49)
    fallback = support.Not().updateMask(db.mask()).rename("fallback")
    result = (filtered.max(1e-20).log10().multiply(10).updateMask(support)
              .unmask(db).updateMask(db.mask()).rename("VV").reproject(grid))
    return result, fallback


def build_inputs():
    area = window()
    county_raw = ee.Image(COUNTY_ID).select("b1")
    county = county_raw.updateMask(county_raw.eq(1)).rename("county").clip(area)
    pre, pre_fallback = refined_lee_db(ee.Image(PRE_ID).select("VV"))
    post, post_fallback = refined_lee_db(ee.Image(POST_ID).select("VV"))
    return {"pre": pre, "post": post, "county": county,
            "pre_fallback": pre_fallback, "post_fallback": post_fallback}


def input_stack(inputs):
    bands = []
    for name in ("pre", "post"):
        bands.append(inputs[name].updateMask(inputs["county"]).unmask(INPUT_NODATA, False).rename(name).toDouble())
    for name in ("county", "pre_fallback", "post_fallback"):
        bands.append(inputs[name].unmask(0, False).rename(name).toUint8())
    return ee.Image.cat(bands).clip(window()).reproject(projection())


def clean_flood(image, county):
    fixed = image.reproject(projection()).clip(window()).updateMask(county)
    flood_only = fixed.updateMask(fixed.eq(1))
    size = flood_only.connectedPixelCount(MIN_COMPONENT, True)
    remove = fixed.eq(1).And(size.unmask(0, False).lt(MIN_COMPONENT))
    return fixed.where(remove, 0).updateMask(fixed.mask()).rename("flood").reproject(projection())


def encode_raster(image, name, county):
    return (image.rename(name).unmask(2, False).where(county.unmask(0, False).neq(1), 255)
            .toUint8().reproject(projection()).clip(window()))


def masked_image(name):
    return ee.Image(0).rename(name).updateMask(ee.Image(0)).reproject(projection())


def build_outputs(inputs, results, methods=("KI",)):
    pre, post, county = (inputs[name] for name in ("pre", "post", "county"))
    output = {}
    for method in methods:
        if method in ("KI", "BO"):
            method_result = results[method]
            water = {}
            for role, source in (("pre", pre), ("post", post)):
                result = method_result[role]
                name = role + "_water"
                water[role] = (source.lt(result["threshold"]).updateMask(county).rename(name)
                               if result["status"] == "OK" else masked_image(name))
                output[method + "_" + name] = water[role]
            flood = (water["post"].And(water["pre"].Not())
                     .updateMask(county).rename("flood"))
            output[method + "_flood_raw"] = flood
            output[method + "_flood_clean"] = clean_flood(flood, county)
        else:
            cd, confirmation = results["CD"]["cd"], results["CD"]["post_water_confirmation"]
            pre_exclusion = results["CD"]["pre_water_exclusion"]
            difference = post.toDouble().subtract(pre.toDouble())
            candidate = (difference.lt(cd["threshold"]).And(difference.lt(0))
                         .updateMask(county).rename("candidate")
                         if cd["status"] == "OK" else masked_image("candidate"))
            confirmed = (candidate.And(post.lt(confirmation["threshold"])).And(pre.lt(pre_exclusion["threshold"]).Not()).rename("confirmed")
                         if cd["status"] == "OK" and confirmation["status"] == "OK" and pre_exclusion["status"] == "OK"
                         else masked_image("confirmed"))
            for name, image in (("cd_candidate", candidate), ("cd_confirmed", confirmed)):
                output["CD_" + name + "_raw"] = image
                output["CD_" + name + "_clean"] = clean_flood(image, county)
    return {name: encode_raster(image, name, county) for name, image in output.items()}
