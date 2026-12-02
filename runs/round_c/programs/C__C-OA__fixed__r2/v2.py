#!/usr/bin/env python3
"""Detect newly inundated land from the supplied Sentinel-1 scene pair."""

import json
import math
import sys
from pathlib import Path

import ee
import runner_io_open


def write_result(status, method, outputs):
    result = {
        "status": status,
        "method": method,
        "outputs": outputs,
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))

    # The helper initializes Earth Engine before any other EE operation.
    inputs = runner_io_open.get_inputs()

    method = {
        "family": (
            "Paired Sentinel-1 dual-polarization intensity-change detection "
            "with antecedent-water exclusion and spatial filtering"
        ),
        "datasets": (
            "COPERNICUS/S1_GRD VV, VH and incidence angle; "
            "NASA/NASADEM_HGT/001 elevation; supplied county mask"
        ),
        "scenes": (
            "Immediate pre-event: " + task["pre_id"]
            + "; post-event: " + task["post_id"]
            + ". No additional SAR scenes are used."
        ),
        "assumptions": (
            "New open-water inundation generally decreases radar intensity "
            "relative to the immediate pre-event scene. Linear radar intensity "
            "is averaged over a 20 m radius before comparison. Pre-existing "
            "water is excluded wherever the pre-event scene has low VV and VH "
            "backscatter, or exceptionally low VV backscatter. A slope screen "
            "and a local spatial-support filter suppress isolated detections."
        ),
        "limitations": (
            "Fixed thresholds cannot fully distinguish flooding from all other "
            "surface changes. Floodwater under dense vegetation or within urban "
            "double-bounce areas may not become radar-dark and may be missed. "
            "Wind, mixed shorelines, antecedent wetness and radar shadow can "
            "cause errors. Water already present in the pre-event scene is "
            "not classified as new flooding. Missing observations remain unknown."
        ),
    }

    try:
        county = inputs["county_mask"]
        pre = ee.Image(task["pre_id"])
        post = ee.Image(task["post_id"])
        bands = ["VV", "VH"]

        t = task["window_transform"]
        width = task["width"]
        height = task["height"]
        corners = [
            [
                t[0] * col + t[1] * row + t[2],
                t[3] * col + t[4] * row + t[5],
            ]
            for col, row in (
                (0, 0),
                (width, 0),
                (width, height),
                (0, height),
            )
        ]
        window = ee.Geometry.Polygon(
            [corners], proj=task["crs"], geodesic=False
        )
        work_region = window.buffer(300)

        def filtered_backscatter(image):
            db = ee.Image(image).select(bands).clip(work_region)
            # Begin arithmetic with the SAR image, preserving its native
            # projection rather than inheriting a constant image's grid.
            linear = db.multiply(math.log(10.0) / 10.0).exp()
            averaged = linear.focal_mean(
                radius=20,
                kernelType="circle",
                units="meters",
                iterations=1,
            )
            return averaged.log10().multiply(10).rename(bands)

        before = filtered_backscatter(pre)
        after = filtered_backscatter(post)

        pre_vv = before.select("VV")
        pre_vh = before.select("VH")
        vv = after.select("VV")
        vh = after.select("VH")

        dvv = vv.subtract(pre_vv)
        dvh = vh.subtract(pre_vh)

        existing_water = (
            pre_vv.lt(-17)
            .And(pre_vh.lt(-23.5))
            .Or(pre_vv.lt(-20))
        )

        open_inundation = (
            vv.lt(-16)
            .And(vh.lt(-22))
            .And(dvv.lt(-2).Or(dvh.lt(-2.5)))
        )

        strong_change = (
            vv.lt(-14)
            .And(vh.lt(-21.5))
            .And(dvv.lt(-4))
            .And(dvh.lt(-2))
        )

        cross_pol_change = (
            vv.lt(-13.5)
            .And(vh.lt(-24))
            .And(dvh.lt(-4))
            .And(dvv.lt(-1.5))
        )

        slope = ee.Terrain.slope(
            ee.Image("NASA/NASADEM_HGT/001").select("elevation")
        )
        candidates = (
            open_inundation.Or(strong_change)
            .Or(cross_pol_change)
            .And(existing_water.Not())
            .And(slope.lt(6))
            .rename("flood")
            .clip(work_region)
        )

        # A small local support test avoids the cost of full-window
        # connected-component enumeration.
        support = candidates.unmask(0).reduceNeighborhood(
            reducer=ee.Reducer.sum(),
            kernel=ee.Kernel.square(
                radius=1, units="pixels", normalize=False
            ),
        )
        flood = candidates.And(support.gte(4))

        valid = (
            pre.select(bands).mask().reduce(ee.Reducer.min())
            .And(post.select(bands).mask().reduce(ee.Reducer.min()))
            .And(pre.select("angle").gt(29))
            .And(pre.select("angle").lt(47))
            .And(post.select("angle").gt(29))
            .And(post.select("angle").lt(47))
        )

        output = (
            flood.unmask(0)
            .rename("flood")
            .toUint8()
            .updateMask(valid)
            .updateMask(county)
            .clip(window)
        )

        # The helper alone performs the export on the prescribed grid.
        receipt = runner_io_open.save_raster(output, "flood")
        write_result("OK", method, {"flood": receipt})

    except Exception as exc:
        # Do not invent a receipt or substitute a constant map if computation
        # cannot be completed.
        detail = str(exc)
        if hasattr(exc, "read"):
            try:
                body = exc.read(8192)
                if isinstance(body, bytes):
                    body = body.decode("utf-8", errors="replace")
                detail += " " + str(body)
            except Exception:
                pass
        print("Flood-map computation could not complete: " + detail, file=sys.stderr)
        method["limitations"] += (
            " The requested raster computation or export could not be "
            "completed in this execution; no completed map is claimed."
        )
        write_result("CANNOT_COMPLETE", method, {})


if __name__ == "__main__":
    main()
