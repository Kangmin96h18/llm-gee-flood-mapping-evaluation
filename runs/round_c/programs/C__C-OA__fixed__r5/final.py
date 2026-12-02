#!/usr/bin/env python3
"""Map newly radar-dark inundation from the supplied Sentinel-1 scene pair."""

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
        "family": (
            "Paired Sentinel-1 VV/VH backscatter-change detection with "
            "linear-power speckle smoothing and terrain screening."
        ),
        "datasets": (
            "COPERNICUS/S1_GRD; NASA/NASADEM_HGT/001; "
            "MERIT/Hydro/v1_0_1; supplied county mask."
        ),
        "scenes": (
            f"Pre-event: {task['pre_id']}; post-event: {task['post_id']}. "
            "No other Sentinel-1 acquisitions are used."
        ),
        "assumptions": (
            "Open inundation generally produces low post-event radar returns "
            "and a decline relative to the same-orbit pre-event observation. "
            "Pre-existing water is excluded using low pre-event VV and VH "
            "backscatter, including a broader exclusion for weak changes. "
            "Weaker flood detections must occupy low terrain relative to "
            "the drainage network."
        ),
        "limitations": (
            "Flooding beneath buildings or dense vegetation may not darken "
            "the radar signal and can be missed. Wind-induced water roughness, "
            "agricultural changes, and radar speckle may cause errors. "
            "The terrain products are coarser than the output grid. "
            "Only one pre-event observation is used."
        ),
    }

    try:
        pre_raw = ee.Image(task["pre_id"])
        post_raw = ee.Image(task["post_id"])

        t = task["window_transform"]
        w, h = task["width"], task["height"]

        def xy(c, r):
            return [
                t[0] * c + t[1] * r + t[2],
                t[3] * c + t[4] * r + t[5],
            ]

        region = ee.Geometry.Polygon(
            [[xy(0, 0), xy(w, 0), xy(w, h), xy(0, h), xy(0, 0)]],
            proj=task["crs"],
            geodesic=False,
        )
        work_region = region.buffer(150)
        kernel = ee.Kernel.square(1, "pixels", True)

        def prepare(raw):
            db = raw.select(["VV", "VH"]).clip(work_region)
            valid = (
                raw.select("angle").gt(29)
                .And(raw.select("angle").lt(47))
                .And(db.select("VV").gt(-45))
                .And(db.select("VH").gt(-50))
            )
            # Starting with the radar bands preserves their native projection.
            power = db.updateMask(valid).multiply(math.log(10) / 10).exp()
            mean_power = power.reduceNeighborhood(
                reducer=ee.Reducer.mean(),
                kernel=kernel,
                skipMasked=True,
            )
            return mean_power.log10().multiply(10).rename(["VV", "VH"])

        pre = prepare(pre_raw)
        post = prepare(post_raw)

        pre_vv = pre.select("VV")
        pre_vh = pre.select("VH")
        vv = post.select("VV")
        vh = post.select("VH")
        drop_vv = pre_vv.subtract(vv)
        drop_vh = pre_vh.subtract(vh)

        existing_water = (
            pre_vv.lt(-16).And(pre_vh.lt(-22))
            .Or(pre_vv.lt(-19).And(pre_vh.lt(-21)))
        )
        possible_prior_water = pre_vv.lt(-14.5).And(pre_vh.lt(-21))

        hand = (
            ee.Image("MERIT/Hydro/v1_0_1")
            .select("hnd")
            .clip(work_region)
            .unmask(0)
        )
        elevation = (
            ee.Image("NASA/NASADEM_HGT/001")
            .select("elevation")
            .clip(work_region)
        )
        slope = ee.Terrain.slope(elevation)

        dark_water = (
            vv.lt(-16)
            .And(vh.lt(-22))
            .And(
                drop_vv.gt(2.5)
                .Or(drop_vv.gt(1.5).And(drop_vh.gt(2.5)))
            )
            .And(hand.lt(30))
            .And(
                possible_prior_water.Not()
                .Or(drop_vv.gt(4).And(drop_vh.gt(3)))
            )
        )
        moderate_water = (
            vv.lt(-14)
            .And(vh.lt(-20))
            .And(drop_vv.gt(3))
            .And(drop_vh.gt(2))
            .And(hand.lt(15))
        )
        strong_change = (
            vv.lt(-12.5)
            .And(vh.lt(-18))
            .And(drop_vv.gt(5))
            .And(drop_vh.gt(3.5))
            .And(hand.lt(25))
        )

        # Spatial smoothing above suppresses isolated radar speckle without
        # requiring a large connected-component computation during export.
        flood = (
            dark_water.Or(moderate_water).Or(strong_change)
            .And(existing_water.Not())
            .And(slope.lt(5))
            .unmask(0)
            .clip(region)
            .rename("flood")
            .toUint8()
            .updateMask(inputs["county_mask"])
        )

        receipt = runner_io_open.save_raster(flood, "flood")
        write_result({
            "status": "OK",
            "method": method,
            "outputs": {"flood": receipt},
        })

    except Exception as exc:
        # Do not invent a receipt if synchronous computation/export fails.
        method["limitations"] += (
            " The program could not complete the synchronous computation or "
            "export. Failure: " + str(exc)[:1500]
        )
        write_result({
            "status": "CANNOT_COMPLETE",
            "method": method,
            "outputs": {},
        })


if __name__ == "__main__":
    main()
