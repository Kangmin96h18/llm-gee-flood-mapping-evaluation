import json
import math
from pathlib import Path
from urllib.error import HTTPError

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
        "family": "Paired-scene dual-polarization SAR change detection",
        "datasets": (
            "COPERNICUS/S1_GRD; NASA/NASADEM_HGT/001; supplied county mask"
        ),
        "scenes": (
            "Pre-event: " + task["pre_id"] + "; post-event: " + task["post_id"]
        ),
        "assumptions": (
            "Exposed floodwater has low post-event radar backscatter and becomes "
            "darker than the corresponding pre-event surface. Pre-existing water "
            "is excluded where the pre-event scene is already dark in both VV "
            "and VH. Spatial averaging reduces speckle. Steep terrain is excluded."
        ),
        "limitations": (
            "A single pre-event scene cannot fully characterize intermittent "
            "water or changing agricultural surfaces. Flooding beneath vegetation "
            "and buildings, double-bounce flooding, and rough water may be missed. "
            "Missing scene coverage is unknown."
        ),
    }

    try:
        t = task["window_transform"]

        def xy(col, row):
            return [
                t[0] * col + t[1] * row + t[2],
                t[3] * col + t[4] * row + t[5],
            ]

        w, h = task["width"], task["height"]
        region = ee.Geometry.Polygon(
            [[xy(0, 0), xy(w, 0), xy(w, h), xy(0, h), xy(0, 0)]],
            proj=task["crs"],
            geodesic=False,
        )
        processing_region = region.buffer(150)
        kernel = ee.Kernel.circle(radius=25, units="meters", normalize=True)

        def prepare(scene_id):
            image = ee.Image(scene_id)
            db = image.select(["VV", "VH"])
            angle = image.select("angle")
            valid = (
                angle.gt(30)
                .And(angle.lt(46))
                .And(db.select("VV").gt(-40))
                .And(db.select("VH").gt(-45))
            )
            db = db.updateMask(valid).clip(processing_region)

            # Start the arithmetic with the SAR image so that its native
            # projection is retained throughout neighborhood processing.
            power = db.multiply(math.log(10) / 10).exp()
            local_power = power.reduceNeighborhood(
                reducer=ee.Reducer.mean(),
                kernel=kernel,
                skipMasked=True,
                optimization="boxcar",
            )
            return local_power.log().multiply(10 / math.log(10)).rename(
                ["VV", "VH"]
            )

        pre = prepare(task["pre_id"])
        post = prepare(task["post_id"])

        pre_vv = pre.select("VV")
        pre_vh = pre.select("VH")
        vv = post.select("VV")
        vh = post.select("VH")

        vv_drop = pre_vv.subtract(vv)
        vh_drop = pre_vh.subtract(vh)

        open_water_change = (
            vv.lt(-15.5)
            .And(vv_drop.gt(2.5))
            .And(vh.lt(-20))
            .And(vh_drop.gt(1))
        )
        cross_polarized_change = (
            vh.lt(-22)
            .And(vh_drop.gt(3))
            .And(vv.lt(-13.5))
            .And(vv_drop.gt(1.5))
        )
        strong_change = (
            vv_drop.gt(4.5)
            .And(vh_drop.gt(3.5))
            .And(vv.lt(-13))
            .And(vh.lt(-20))
        )

        existing_water = pre_vv.lt(-17).And(pre_vh.lt(-23))
        slope = ee.Terrain.slope(
            ee.Image("NASA/NASADEM_HGT/001").select("elevation")
        )

        flood = (
            open_water_change.Or(cross_polarized_change).Or(strong_change)
            .And(existing_water.Not())
            .And(slope.lt(7))
            .rename("flood")
            .updateMask(inputs["county_mask"])
            .toUint8()
        )

        receipt = runner_io_open.save_raster(flood, "flood")
        write_result({
            "status": "OK",
            "method": method,
            "outputs": {"flood": receipt},
        })

    except Exception as exc:
        detail = str(exc)
        if isinstance(exc, HTTPError):
            try:
                detail += ": " + exc.read(4096).decode("utf-8", errors="replace")
            except Exception:
                pass
        method["limitations"] += (
            " Execution could not complete a valid raster export: " + detail
        )
        write_result({
            "status": "CANNOT_COMPLETE",
            "method": method,
            "outputs": {},
        })


if __name__ == "__main__":
    main()
