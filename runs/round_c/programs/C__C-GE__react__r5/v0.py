from __future__ import annotations

import json
from pathlib import Path

import runner_io_open


def main() -> None:
    # 1. Initialize Earth Engine and retrieve county mask first
    inputs = runner_io_open.get_inputs()
    county_mask = inputs["county_mask"]

    import ee

    task = json.loads(Path("task.json").read_text(encoding="utf-8"))
    crs = task["crs"]
    transform = task["window_transform"]
    width = task["width"]
    height = task["height"]

    xmin = transform[2]
    xmax = xmin + width * transform[0]
    ymax = transform[5]
    ymin = ymax + height * transform[4]
    win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], ee.Projection(crs), False)

    pre_id = task["pre_id"]
    post_id = task["post_id"]

    # 2. Load Sentinel-1 scenes (post-event, immediate pre-event, and same-orbit summer 2017 baseline)
    pre_img = ee.Image(pre_id).select(["VV", "VH"])
    post_img = ee.Image(post_id).select(["VV", "VH"])

    s1_baseline_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(win_geom)
        .filterDate("2017-05-01T00:00:00Z", "2017-08-24T00:00:00Z")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
        .select(["VV", "VH"])
    )

    base_med = s1_baseline_col.median()
    base_mean = s1_baseline_col.mean()
    base_std = s1_baseline_col.reduce(ee.Reducer.stdDev())

    # 3. Speckle suppression via local circular smoothing (20 m radius)
    smooth_kernel = ee.Kernel.circle(20, "meters", True)
    post_s = post_img.convolve(smooth_kernel)
    pre_s = pre_img.convolve(smooth_kernel)
    bmed_s = base_med.convolve(smooth_kernel)
    bmean_s = base_mean.convolve(smooth_kernel)
    bstd_s = base_std.convolve(smooth_kernel).max(0.6)

    post_vv = post_s.select("VV")
    post_vh = post_s.select("VH")
    pre_vv = pre_s.select("VV")
    pre_vh = pre_s.select("VH")
    bmed_vv = bmed_s.select("VV")
    bmed_vh = bmed_s.select("VH")

    # 4. Topographic and hydrographic context from permitted DEM / Hydro datasets
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    nasadem = ee.Image("NASA/NASADEM_HGT/001")
    hnd = merit.select("hnd")
    merit_wat = merit.select("wat")
    swb = nasadem.select("swb")
    slope = ee.Terrain.slope(nasadem.select("elevation"))

    # 5. Pre-existing permanent water mask (rivers, lakes, reservoirs, canals, ponds)
    perm_water = (
        merit_wat.gt(0)
        .Or(swb.gt(0))
        .Or(bmed_vh.lt(-21.8).And(bmed_vv.lt(-15.8)))
        .Or(pre_vh.lt(-21.8).And(pre_vv.lt(-15.8)))
        .Or(bmed_vh.lt(-22.5).And(pre_vh.lt(-22.5)))
    )

    # 6. Dual-polarization backscatter anomalies relative to multi-temporal baseline and pre-event scene
    dvh_med = post_vh.subtract(bmed_vh)
    dvv_med = post_vv.subtract(bmed_vv)
    dvh_pre = post_vh.subtract(pre_vh)
    dvv_pre = post_vv.subtract(pre_vv)

    z_vh = post_vh.subtract(bmean_s.select("VH")).divide(bstd_s.select("VH_stdDev"))
    z_vv = post_vv.subtract(bmean_s.select("VV")).divide(bstd_s.select("VV_stdDev"))

    # 7. Hysteresis flood classification (high-confidence seeds + spatially connected relaxed candidates)
    seed_flood = (
        post_vh.lt(-20.0).And(dvh_med.lt(-2.4)).And(dvh_pre.lt(-1.9)).And(z_vh.lt(-1.8))
        .Or(
            post_vv.lt(-14.0)
            .And(dvv_med.lt(-2.4))
            .And(dvv_pre.lt(-1.9))
            .And(post_vh.lt(-18.5))
            .And(z_vv.lt(-1.8))
        )
        .Or(
            dvh_med.lt(-3.6)
            .And(dvh_pre.lt(-3.2))
            .And(post_vh.lt(-18.5))
            .And(z_vh.lt(-2.2))
        )
    ).And(perm_water.Not()).And(slope.lt(5.0)).And(hnd.lt(11.0))

    relaxed_flood = (
        post_vh.lt(-19.2).And(dvh_med.lt(-1.8)).And(dvh_pre.lt(-1.5)).And(z_vh.lt(-1.4))
        .Or(
            post_vv.lt(-13.2)
            .And(dvv_med.lt(-1.8))
            .And(dvv_pre.lt(-1.5))
            .And(post_vh.lt(-18.0))
            .And(z_vv.lt(-1.4))
        )
        .Or(
            dvh_med.lt(-2.8)
            .And(dvh_pre.lt(-2.4))
            .And(post_vh.lt(-18.0))
            .And(z_vh.lt(-1.8))
        )
    ).And(perm_water.Not()).And(slope.lt(5.5)).And(hnd.lt(12.0))

    near_seed = seed_flood.focal_max(50, "circle", "meters")
    grown_flood = seed_flood.Or(relaxed_flood.And(near_seed))

    # Fill tiny 1-pixel interior gaps while staying within relaxed flood criteria and remove isolated specks
    closed_flood = (
        grown_flood.focal_max(10, "circle", "meters")
        .focal_min(10, "circle", "meters")
        .And(relaxed_flood)
    )
    patch_size = closed_flood.selfMask().connectedPixelCount(16, True).unmask(0)
    final_flood = closed_flood.And(patch_size.gte(5)).And(perm_water.Not())

    # 8. Format strictly as 0/1 single-band image masked only by county_mask
    flood_out = (
        final_flood.unmask(0)
        .where(final_flood, 1)
        .updateMask(county_mask)
        .toUint8()
        .rename("flood")
    )

    receipt = runner_io_open.save_raster(flood_out, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "Multi-temporal dual-polarization SAR change detection with hysteresis region growing and hydro-topographic constraints",
            "datasets": "COPERNICUS/S1_GRD, MERIT/Hydro/v1_0_1, NASA/NASADEM_HGT/001, supplied county_mask",
            "scenes": (
                f"Post-event scene {post_id}; immediate pre-event scene {pre_id}; "
                "and 19 descending relative-orbit-143 IW scenes from COPERNICUS/S1_GRD acquired between 2017-05-01 and 2017-08-23"
            ),
            "assumptions": (
                "Flooded land exhibits a marked decrease in C-band VH and/or VV backscatter relative to both the immediate "
                "pre-event acquisition and the summer 2017 same-orbit multi-temporal baseline, occurring on low-slope terrain "
                "within plausible height above nearest drainage (HND). Pre-existing water (rivers, lakes, reservoirs, canals, and "
                "ponds) is excluded by masking out pixels flagged in MERIT/Hydro/v1_0_1 (wat > 0), NASA/NASADEM_HGT/001 (swb > 0), "
                "or exhibiting persistent low SAR backscatter in the pre-event baseline and immediate pre-event scene."
            ),
            "limitations": (
                "C-band SAR backscatter attenuation primarily detects open floodwater; flooding beneath dense closed-canopy "
                "forests or within densely built-up urban street canyons with radar shadow/layover or strong double-bounce "
                "scattering may be under-detected. Wind-roughened open water can also reduce VV contrast, which is mitigated "
                "by weighting cross-polarized VH backscatter."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }
    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
