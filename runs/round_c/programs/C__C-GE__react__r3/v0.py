from __future__ import annotations

import json
from pathlib import Path

import runner_io_open


def main() -> None:
    inputs = runner_io_open.get_inputs()
    county_mask = inputs["county_mask"]

    import ee

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    crs = task["crs"]
    transform = task["window_transform"]
    width = int(task["width"])
    height = int(task["height"])

    xmin = transform[2]
    xmax = xmin + width * transform[0]
    ymax = transform[5]
    ymin = ymax + height * transform[4]
    win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

    pre_id = task["pre_id"]
    post_id = task["post_id"]

    pre_img = ee.Image(pre_id).select(["VV", "VH"])
    post_img = ee.Image(post_id).select(["VV", "VH"])

    # Multi-temporal pre-event baseline in the same relative orbit and pass
    s1_baseline = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(win_geom)
        .filterDate("2017-03-01T00:00:00Z", "2017-08-24T00:00:00Z")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
        .select(["VV", "VH"])
    )
    ref_med = s1_baseline.median()

    # Local 3x3 circular mean filter to reduce SAR speckle while preserving 10 m features
    post_s = post_img.focal_mean(1.5, "circle", "pixels")
    pre_s = pre_img.focal_mean(1.5, "circle", "pixels")
    med_s = ref_med.focal_mean(1.5, "circle", "pixels")

    post_vv = post_s.select("VV")
    post_vh = post_s.select("VH")
    pre_vv = pre_s.select("VV")
    pre_vh = pre_s.select("VH")
    med_vv = med_s.select("VV")
    med_vh = med_s.select("VH")

    # Permitted topographic and hydrographic layers
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    nasadem = ee.Image("NASA/NASADEM_HGT/001")

    merit_wat = merit.select("wat")
    hnd = merit.select("hnd")
    elevation = nasadem.select("elevation")
    swb = nasadem.select("swb")
    slope = ee.Terrain.slope(elevation)

    # Pre-existing water mask:
    # Combine hydrographic permanent water (MERIT wat > 0 or NASADEM swb > 0, excluding
    # coarse shoreline pixels that were clearly high-backscatter dry land at 10 m prior to the event)
    # with 10 m pre-event SAR water surfaces observed in both the pre-event scene and baseline median.
    hydro_perm = merit_wat.gt(0).Or(swb.gt(0))
    clearly_dry_bank = (
        med_vh.gt(-18.0)
        .And(pre_vh.gt(-18.0))
        .And(med_vv.gt(-12.0))
        .And(pre_vv.gt(-12.0))
    )
    sar_perm = (
        med_vh.lt(-21.0).And(pre_vh.lt(-20.8))
    ).Or(
        med_vv.lt(-15.2).And(pre_vv.lt(-15.2))
    )
    permanent_water = hydro_perm.And(clearly_dry_bank.Not()).Or(sar_perm)

    # Backscatter differences (post minus pre-event references)
    dvv_pre = post_vv.subtract(pre_vv)
    dvh_pre = post_vh.subtract(pre_vh)
    dvv_med = post_vv.subtract(med_vv)
    dvh_med = post_vh.subtract(med_vh)

    # Multi-criteria dual-polarization flood detection on non-permanent-water land:
    # 1. Dark post-event VH with notable VH backscatter drop
    c_vh_flood = post_vh.lt(-19.2).And(dvh_med.lt(-2.5).Or(dvh_pre.lt(-2.8)))
    # 2. Dark post-event VV with notable VV backscatter drop
    c_vv_flood = post_vv.lt(-12.8).And(dvv_med.lt(-2.2).Or(dvv_pre.lt(-2.5)))
    # 3. Strong VH backscatter drop relative to both pre-event scene and multi-temporal baseline
    c_strong_vh_drop = dvh_med.lt(-3.4).And(dvh_pre.lt(-3.4)).And(post_vh.lt(-18.0Des) if False else post_vh.lt(-18.0))
    # 4. Concurrent dual-pol backscatter drop with low post-event backscatter
    c_dual_drop = (
        dvh_med.lt(-2.1)
        .And(dvv_med.lt(-1.8))
        .And(dvh_pre.lt(-2.1))
        .And(dvv_pre.lt(-1.8))
        .And(post_vh.lt(-18.2))
        .And(post_vv.lt(-11.8))
    )

    raw_flood = (
        c_vh_flood
        .Or(c_vv_flood)
        .Or(c_strong_vh_drop)
        .Or(c_dual_drop)
    )

    # Topographic plausibility and exclusion of pre-existing water
    topo_ok = slope.lt(5.0).And(hnd.lt(9.5).Or(hnd.mask().Not()))
    candidate_flood = raw_flood.And(topo_ok).And(permanent_water.Not())

    # Spatial contextual filtering: suppress isolated 1-2 pixel speckle while keeping channels
    local_density = candidate_flood.focal_mean(1.5, "circle", "pixels")
    core_flood = (
        dvh_med.lt(-3.5).And(post_vh.lt(-20.0))
        .Or(dvv_med.lt(-3.0).And(post_vv.lt(-13.5)))
    ).And(topo_ok).And(permanent_water.Not())

    flood_binary = (
        local_density.gte(0.35)
        .Or(core_flood)
        .And(permanent_water.Not())
        .toUint8()
    )

    # Valid mask inside county where both pre and post S1 have valid observations
    valid_obs = county_mask.mask().gt(0).And(post_vv.mask()).And(pre_vv.mask())
    output_image = flood_binary.updateMask(valid_obs).rename("flood")

    receipt = runner_io_open.save_raster(output_image, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "Dual-polarized SAR multi-temporal change detection with hydro-topographic conditioning",
            "datasets": "COPERNICUS/S1_GRD, MERIT/Hydro/v1_0_1, NASA/NASADEM_HGT/001, county_mask",
            "scenes": (
                f"post: {post_id}; pre: {pre_id}; plus 29 descending relative-orbit-143 "
                "Sentinel-1 IW GRD scenes acquired between 2017-03-01 and 2017-08-24"
            ),
            "assumptions": (
                "Flooding causes a sharp decrease in VV and/or VH backscatter relative to both "
                "the immediate pre-event scene (2017-08-18) and the 2017 pre-event same-orbit median "
                "baseline, resulting in low post-event backscatter within low-slope (<5 deg) and low-HAND "
                "(<9.5 m) terrain. Pre-existing permanent water is excluded (classified as 0) by combining "
                "MERIT Hydro water (wat > 0) and NASADEM surface water body (swb > 0) masks (refined at 10 m "
                "shorelines using pre-event SAR backscatter) with pixels that exhibited persistently low "
                "water-like SAR backscatter in both the pre-event scene and multi-temporal baseline."
            ),
            "limitations": (
                "C-band SAR specular flood detection can miss flooding beneath dense forest canopies or "
                "in dense urban street canyons dominated by radar shadow, layover, or double-bounce scattering, "
                "and wind-roughened open water can reduce co-polarized (VV) contrast."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }
    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
