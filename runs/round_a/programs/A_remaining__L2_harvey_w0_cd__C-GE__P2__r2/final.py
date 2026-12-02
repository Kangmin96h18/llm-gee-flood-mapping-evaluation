import json
import math
from pathlib import Path
import ee
import runner_io_main as rio


def cd_threshold(n, sum_d, sum_d2, k):
    n = int(n)
    if n <= 0:
        return {
            "status": "NO_VALID_PIXELS",
            "mean": None,
            "std": None,
            "threshold": None,
        }
    sum_d = float(sum_d)
    sum_d2 = float(sum_d2)
    k = float(k)
    mean = sum_d / n
    var = sum_d2 / n - mean ** 2
    std = math.sqrt(max(var, 0.0))
    threshold = mean - k * std
    return {
        "status": "OK",
        "mean": float(mean),
        "std": float(std),
        "threshold": float(threshold),
    }


def window_region(cfg):
    tr = cfg["window_transform"]
    width = int(cfg["width"])
    height = int(cfg["height"])
    left = float(tr[2])
    top = float(tr[5])
    right = left + width * float(tr[0])
    bottom = top + height * float(tr[4])
    return ee.Geometry.Rectangle(
        [left, bottom, right, top],
        proj=ee.Projection(cfg["crs"]),
        geodesic=False,
    )


def main():
    cfg = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = rio.get_inputs()
    county = inputs["county_mask"]

    pre_vv = ee.Image(cfg["pre_id"]).select("VV").toDouble()
    post_vv = ee.Image(cfg["post_id"]).select("VV").toDouble()

    d = post_vv.subtract(pre_vv).toDouble().updateMask(county).rename("d")
    d2 = d.multiply(d).toDouble().rename("d2")

    reducer = (
        ee.Reducer.count().unweighted()
        .combine(ee.Reducer.sum().unweighted(), sharedInputs=True)
    )
    raw = (
        ee.Image.cat([d, d2])
        .reduceRegion(
            reducer=reducer,
            geometry=window_region(cfg),
            crs=cfg["crs"],
            crsTransform=cfg["window_transform"],
            maxPixels=int(cfg.get("max_pixels", 100000000)),
            tileScale=int(cfg.get("tile_scale", 4)),
            bestEffort=False,
        )
        .getInfo()
    )

    n = int(raw.get("d_count") or 0)
    if n > 0:
        sum_d = float(raw.get("d_sum") or 0.0)
        sum_d2 = float(raw.get("d2_sum") or 0.0)
    else:
        sum_d = 0
        sum_d2 = 0

    k = float(cfg["k"])
    stats = cd_threshold(n, sum_d, sum_d2, k)

    wc = inputs["jrc_waterclass"]
    obs = inputs["jrc_valid_obs"]
    known = (
        wc.eq(1)
        .Or(wc.eq(2))
        .Or(wc.eq(3))
        .unmask(0)
        .Or(wc.mask().Not().And(obs.gt(0)).unmask(0))
    )
    permanent = wc.eq(3).unmask(0)

    valid_mask = county.mask().And(pre_vv.mask()).And(post_vv.mask()).And(known)
    if stats["status"] == "OK" and stats["threshold"] is not None:
        flood = (
            d.lt(stats["threshold"])
            .And(permanent.Not())
            .updateMask(valid_mask)
        )
    else:
        flood = ee.Image(0).updateMask(ee.Image(0)).updateMask(county)

    flood_receipt = rio.save_raster(flood, "flood")
    if flood_receipt.get("status") != "completed":
        raise RuntimeError(f"Flood raster export did not complete: {flood_receipt}")

    result = {
        "status": stats["status"],
        "n": int(n),
        "sum_d": sum_d,
        "sum_d2": sum_d2,
        "mean": stats["mean"],
        "std": stats["std"],
        "threshold": stats["threshold"],
        "outputs": {
            "flood": flood_receipt,
        },
    }
    Path("result.json").write_text(
        json.dumps(result, allow_nan=False, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
