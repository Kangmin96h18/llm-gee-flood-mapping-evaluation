import json
import math


def cd_threshold(n, sum_d, sum_d2, k):
    if n == 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }

    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    return {
        "status": "OK",
        "mean": mean,
        "std": std,
        "threshold": mean - k * std,
    }


def main():
    with open("task.json", "r", encoding="utf-8") as handle:
        task = json.load(handle)

    import runner_io_main

    inputs = runner_io_main.get_inputs()

    import ee

    if isinstance(inputs, dict):
        county = inputs["county_mask"]
        waterclass = inputs["jrc_waterclass"]
        valid_obs = inputs["jrc_valid_obs"]
    else:
        county, waterclass, valid_obs = inputs

    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])

    a, b, c, d, e, f = transform
    corners = [
        (a * col + b * row + c, d * col + e * row + f)
        for col, row in (
            (0, 0),
            (width, 0),
            (0, height),
            (width, height),
        )
    ]
    rectangle = ee.Geometry.Rectangle(
        [
            min(x for x, y in corners),
            min(y for x, y in corners),
            max(x for x, y in corners),
            max(y for x, y in corners),
        ],
        proj=ee.Projection(crs),
        geodesic=False,
    )

    def on_grid(image):
        return image.reproject(crs=crs, crsTransform=transform)

    county = on_grid(county).eq(1)
    pre = on_grid(ee.Image(task["pre_id"]).select("VV").toDouble())
    post = on_grid(ee.Image(task["post_id"]).select("VV").toDouble())
    difference = post.subtract(pre).rename("difference").updateMask(county)

    reduction_image = (
        difference.rename("count_input")
        .addBands(difference.rename("sum_input"))
        .addBands(difference.multiply(difference).rename("square_input"))
    )

    # Name each constituent output before combining so no intermediate
    # reducer has duplicate output names.
    count_reducer = ee.Reducer.count().unweighted().setOutputs(["n"])
    sum_reducer = ee.Reducer.sum().unweighted().setOutputs(["sum_d"])
    square_reducer = ee.Reducer.sum().unweighted().setOutputs(["sum_d2"])
    reducer = count_reducer.combine(
        reducer2=sum_reducer,
        sharedInputs=False,
    ).combine(
        reducer2=square_reducer,
        sharedInputs=False,
    )

    statistics = reduction_image.reduceRegion(
        reducer=reducer,
        geometry=rectangle,
        crs=crs,
        crsTransform=transform,
        maxPixels=int(task["max_pixels"]),
        tileScale=task["tile_scale"],
        bestEffort=False,
    ).getInfo()

    n = int(statistics.get("n") or 0)
    if n == 0:
        sum_d = 0
        sum_d2 = 0
    else:
        sum_d = float(statistics["sum_d"])
        sum_d2 = float(statistics["sum_d2"])

    calculated = cd_threshold(n, sum_d, sum_d2, float(task["k"]))

    if calculated["status"] == "NO_VALID_PIXELS":
        flood = on_grid(ee.Image.constant(0)).updateMask(ee.Image.constant(0))
    else:
        waterclass = on_grid(waterclass)
        valid_obs = on_grid(valid_obs)

        wc_values = waterclass.unmask(0, False)
        wc_present = waterclass.mask().unmask(0, False).gt(0)

        known_explicit = (
            wc_values.eq(1)
            .Or(wc_values.eq(2))
            .Or(wc_values.eq(3))
        )
        known_from_observations = wc_present.Not().And(
            valid_obs.unmask(0, False).gt(0)
        )
        known = known_explicit.Or(known_from_observations)
        permanent = wc_values.eq(3)

        flood = (
            difference.lt(calculated["threshold"])
            .And(permanent.Not())
            .updateMask(known)
            .updateMask(county)
        )

    receipt = runner_io_main.save_raster(flood.rename("flood"), "flood")

    result = {
        "status": calculated["status"],
        "n": n,
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": calculated["mean"],
        "std": calculated["std"],
        "threshold": calculated["threshold"],
        "outputs": {"flood": receipt},
    }
    with open("result.json", "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
