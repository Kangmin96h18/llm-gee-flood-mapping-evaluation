#!/usr/bin/env python3
"""Produce a binary flood map from the supplied pre/post Sentinel-1 pair."""
import json
import math
from pathlib import Path

import ee
import runner_io_open


def write_result(result):
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_open.get_inputs()

    method = {
        "family": "Matched-pair Sentinel-1 backscatter-change water detection",
        "datasets": (
            "COPERNICUS/S1_GRD; NASA/NASADEM_HGT/001; supplied county mask"
        ),
        "scenes": (
            "Pre-event: " + task["pre_id"]
            + "; post-event: " + task["post_id"]
        ),
        "assumptions": (
            "New open-water inundation is dark in the post-event scene and "
            "has lower backscatter than the pre-event scene. Pre-existing "
            "water is excluded where the pre-event scene has both low VV "
            "and low VH backscatter. Intensity averaging reduces speckle. "
            "Steep terrain and isolated small detections are excluded."
        ),
        "limitations": (
            "A single pre-event scene cannot identify all seasonal water. "
            "Smooth soil and agricultural changes can resemble inundation. "
            "Flooding beneath vegetation or in built-up areas may not darken "
            "and can be missed. Small features are suppressed by spatial "
            "filtering. Invalid observations remain unknown."
        ),
    }

    try:
        county = inputs["county_mask"]
        transform = task["window_transform"]
        width = task["width"]
        height = task["height"]

        def point(col, row):
            return [
                transform[0] * col + transform[1] * row + transform[2],
                transform[3] * col + transform[4] * row + transform[5],
            ]

        # Bound processing while retaining a margin for neighborhood filters.
        xs = []
        ys = []
        for col, row in ((0, 0), (width, 0), (width, height), (0, height)):
            x, y = point(col, row)
            xs.append(x)
            ys.append(y)
        region = ee.Geometry.Rectangle(
            [
                min(xs) - 200,
                min(ys) - 200,
                max(xs) + 200,
                max(ys) + 200,
            ],
            proj=task["crs"],
            geodesic=False,
        )

        pre_raw = ee.Image(task["pre_id"])
        post_raw = ee.Image(task["post_id"])

        def prepare(raw):
            raw = ee.Image(raw)
            bands = raw.select(["VV", "VH"]).clip(region)
            valid = (
                raw.select("angle").gt(29)
                .And(raw.select("angle").lt(46))
                .And(raw.select("VV").gt(-40))
                .And(raw.select("VH").gt(-45))
            ).clip(region)

            # Start with the radar image, not a constant image, so that
            # neighborhood operations retain the radar's native projection.
            intensity = bands.multiply(math.log(10.0) / 10.0).exp()
            averaged = intensity.updateMask(valid).focal_mean(
                radius=20,
                kernelType="circle",
                units="meters",
                iterations=1,
            )
            return (
                averaged.max(1e-10).log10().multiply(10)
                .rename(["VV", "VH"])
                .updateMask(valid)
            )

        pre = prepare(pre_raw)
        post = prepare(post_raw)

        pre_vv = pre.select("VV")
        pre_vh = pre.select("VH")
        post_vv = post.select("VV")
        post_vh = post.select("VH")
        vv_drop = pre_vv.subtract(post_vv)
        vh_drop = pre_vh.subtract(post_vh)

        preexisting_water = pre_vv.lt(-17.5).And(pre_vh.lt(-23.5))

        ordinary_water = post_vv.lt(-16).And(vv_drop.gt(2.5))
        very_dark_water = post_vv.lt(-19).And(vv_drop.gt(1.8))
        dual_polarization_water = (
            post_vv.lt(-13.5)
            .And(post_vh.lt(-23))
            .And(vv_drop.gt(2))
            .And(vh_drop.gt(3))
        )

        dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
        gentle_terrain = ee.Terrain.slope(dem).lt(5)

        valid = (
            pre.mask().reduce(ee.Reducer.min())
            .And(post.mask().reduce(ee.Reducer.min()))
            .And(dem.mask())
            .And(county)
        )

        candidate = (
            ordinary_water.Or(very_dark_water)
            .Or(dual_polarization_water)
            .And(preexisting_water.Not())
            .And(gentle_terrain)
            .rename("flood")
            .unmask(0)
            .updateMask(valid)
            .toUint8()
            .reproject(crs=task["crs"], crsTransform=transform)
        )

        # Count connected candidate pixels on the fixed grid. Only this
        # intermediate is self-masked; the final image retains zero values.
        sizes = candidate.selfMask().connectedPixelCount(
            maxSize=64, eightConnected=True
        )
        flood = (
            candidate.And(sizes.unmask(0).gte(8))
            .unmask(0)
            .updateMask(valid)
            .rename("flood")
            .toUint8()
        )

        receipt = runner_io_open.save_raster(flood, "flood")
        write_result({
            "status": "OK",
            "method": method,
            "outputs": {"flood": receipt},
        })

    except Exception as exc:
        # Do not fabricate a receipt if synchronous processing or export fails.
        method["limitations"] += (
            " Processing or export could not be completed: "
            + type(exc).__name__ + ": " + str(exc)[:1500]
        )
        write_result({
            "status": "CANNOT_COMPLETE",
            "method": method,
            "outputs": {},
        })


if __name__ == "__main__":
    main()
