import json
from pathlib import Path

import ee
import runner_io_open


def main():
    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    inputs = runner_io_open.get_inputs()
    county = inputs["county_mask"]

    transform = task["window_transform"]
    width = task["width"]
    height = task["height"]

    def xy(col, row):
        return [
            transform[0] * col + transform[1] * row + transform[2],
            transform[3] * col + transform[4] * row + transform[5],
        ]

    region = ee.Geometry.Polygon(
        [[xy(0, 0), xy(width, 0), xy(width, height), xy(0, height), xy(0, 0)]],
        proj=task["crs"],
        geodesic=False,
    )
    processing_region = region.buffer(500)

    pre_raw = ee.Image(task["pre_id"])
    post_raw = ee.Image(task["post_id"])

    # Use only pre-event, same-platform, same-orbit observations. Restricting
    # the collection this way avoids treating viewing-geometry changes as floods.
    reference_raw = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(region)
        .filterDate("2017-06-15", "2017-08-24")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("platform_number", pre_raw.get("platform_number")))
        .filter(
            ee.Filter.eq(
                "relativeOrbitNumber_start",
                pre_raw.get("relativeOrbitNumber_start"),
            )
        )
        .filter(
            ee.Filter.eq(
                "orbitProperties_pass", pre_raw.get("orbitProperties_pass")
            )
        )
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .sort("system:time_start", False)
        .limit(5)
    )

    kernel = ee.Kernel.circle(radius=25, units="meters", normalize=True)

    def smooth_sar(image):
        image = ee.Image(image)
        db = image.select(["VV", "VH"])
        valid = (
            image.select("angle").gt(30)
            .And(image.select("angle").lt(46))
            .And(db.select("VV").gt(-40))
            .And(db.select("VH").gt(-45))
        )
        db = db.updateMask(valid).clip(processing_region)
        # Average radar intensity, not logarithmic backscatter.
        power = ee.Image.constant(10).pow(db.divide(10))
        averaged = power.reduceNeighborhood(
            reducer=ee.Reducer.mean(),
            kernel=kernel,
            skipMasked=True,
        )
        return (
            averaged.log10().multiply(10)
            .rename(["VV", "VH"])
            .copyProperties(image, ["system:time_start"])
        )

    references = reference_raw.map(smooth_sar)
    baseline = references.median()
    immediate_pre = smooth_sar(pre_raw)
    post = smooth_sar(post_raw)

    vv = post.select("VV")
    vh = post.select("VH")
    ref_vv = baseline.select("VV")
    ref_vh = baseline.select("VH")
    vv_drop = ref_vv.subtract(vv)
    vh_drop = ref_vh.subtract(vh)

    # Water-like backscatter must be accompanied by temporal darkening.
    # A second, cross-polarized test admits moderately rough water surfaces.
    open_water_change = (
        vv.lt(-15.5)
        .And(vv_drop.gt(2.5))
        .And(vh.lt(-20))
        .And(vh_drop.gt(1.0))
    )
    cross_pol_change = (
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

    # Repeatedly dark pre-event surfaces are treated as existing water.
    # The immediate pre-event observation also protects small water bodies
    # whose apparent brightness varies between historical acquisitions.
    def pre_water(image):
        image = ee.Image(image)
        return (
            image.select("VV").lt(-17)
            .And(image.select("VH").lt(-23))
            .rename("water")
        )

    water_frequency = references.map(pre_water).mean()
    existing_water = (
        water_frequency.gte(0.6)
        .Or(ref_vv.lt(-17.5).And(ref_vh.lt(-23)))
        .Or(
            immediate_pre.select("VV").lt(-18)
            .And(immediate_pre.select("VH").lt(-24))
        )
    )

    # Steep slopes are unlikely to support standing floodwater and can
    # generate radar-shadow change artifacts.
    elevation = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    slope = ee.Terrain.slope(elevation)

    candidate = (
        open_water_change.Or(cross_pol_change).Or(strong_change)
        .And(existing_water.Not())
        .And(slope.lt(7))
    )

    # Establish the requested grid before measuring connected patch sizes.
    candidate = (
        candidate.rename("flood")
        .reproject(crs=task["crs"], crsTransform=transform)
        .clip(processing_region)
    )
    component_size = candidate.selfMask().connectedPixelCount(
        maxSize=100, eightConnected=True
    )
    retained = candidate.And(component_size.unmask(0).gte(8))

    valid = (
        post.mask().reduce(ee.Reducer.min())
        .And(baseline.mask().reduce(ee.Reducer.min()))
        .And(immediate_pre.mask().reduce(ee.Reducer.min()))
    )

    flood = (
        retained.unmask(0)
        .updateMask(valid)
        .updateMask(county)
        .rename("flood")
        .toUint8()
    )

    receipt = runner_io_open.save_raster(flood, "flood")
    result = {
        "status": "OK",
        "method": {
            "family": "Dual-polarization multitemporal SAR darkening and water detection",
            "datasets": "COPERNICUS/S1_GRD; NASA/NASADEM_HGT/001; supplied county mask",
            "scenes": (
                "Post-event: " + task["post_id"]
                + "; immediate pre-event: " + task["pre_id"]
                + "; reference: up to five same-platform, same-relative-orbit "
                "dual-polarization IW acquisitions from 2017-06-15 through "
                "2017-08-23, most recent first."
            ),
            "assumptions": (
                "Flooded exposed surfaces become darker in VV and VH relative "
                "to a pre-event median. Pre-existing water is excluded using "
                "repeated pre-event dark-water observations, a dark median "
                "reference, and very dark water in the supplied pre-event scene. "
                "Intensity is spatially averaged over a 25 m radius. Standing "
                "floodwater is assumed unlikely on slopes of seven degrees or more."
            ),
            "limitations": (
                "Radar-darkening detection can omit water beneath vegetation "
                "or buildings, rough water, and double-bounce flooding. Changes "
                "in agricultural surfaces or soil moisture can cause false "
                "detections. Small patches below eight connected 10 m pixels "
                "are removed. Missing SAR coverage is unknown."
            ),
        },
        "outputs": {"flood": receipt},
    }
    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
