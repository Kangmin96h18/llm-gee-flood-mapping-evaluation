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

    # 2. Load Sentinel-1 scenes (post-event, immediate pre-event, and summer 2017 same-orbit S1B baseline)
    pre_img = ee.Image(pre_id).select(["VV", "VH"])
    post_img = ee.Image(post_id).select(["VV", "VH"])

    s1_baseline_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(win_geom)
        .filterDate("2017-06-01T00:00:00Z", "2017-08-24T00:00:00Z")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
        .filter(ee.Filter.eq("platform_number", "B"))
        .select(["VV", "VH"])
    )
    base_med = s1_baseline_col.median()

    # 3. Speckle suppression via 25 m circular focal mean
    post_s = post_img.focal_mean(25, "circle", "meters")
    pre_s = pre_img.focal_mean(25, "circle", "meters")
    base_s = base_med.focal_mean(25, "circle", "meters")

    post_vv = post_s.select("VV")
    post_vh = post_s.select("VH")
    pre_vv = pre_s.select("VV")
    pre_vh = pre_s.select("VH")
    base_vv = base_s.select("VV")
    base_vh = base_s.select("VH")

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
        .Or(pre_vh.lt(-21.8).And(pre_vv.lt(-15.8)))
    )

    # 6. Dual-polarization backscatter change relative to both summer baseline and immediate pre-event scene
    ref_vh = base_vh.max(pre_vh.subtract(0.4))
    ref_vv = base_vv.max(pre_vv.subtract(0.4))
    dvh = post_vh.subtract(ref_vh)
    dvv = post_vv.subtract(ref_vv)

    vh_flood = post_vh.lt(-19.8).And(dvh.lt(-2.3)).Or(dvh.lt(-3.5))
    vv_flood = post_vv.lt(-13.8).And(dvv.lt(-2.4))

    final_flood = (
        post_vh.lt(-18.2)
        .And(vh_flood.Or(vv_flood))
        .And(perm_water.Not())
        .And(hnd.lt(10.0))
        .And(slope.lt(5.0))
    )

    # 7. Format strictly as 0/1 single-band image masked only by county_mask
    flood_out = (
        final_flood.unmask(0)
        .updateMask(county_mask)
        .toUint8()
        .rename("flood")
    )

    receipt = runner_io_open.save_raster(flood_out, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "Multi-temporal dual-polarization SAR change detection with hydro-topographic constraints",
            "datasets": "COPERNICUS/S1_GRD, MERIT/Hydro/v1_0_1, NASA/NASADEM_HGT/001, supplied county_mask",
            "scenes": (
                f"Post-event scene {post_id}; immediate pre-event scene {pre_id}; "
                "and summer 2017 Sentinel-1B IW descending relative-orbit-143 scenes from COPERNICUS/S1_GRD (2017-06-01 to 2017-08-23)"
            ),
            "assumptions": (
                "Flooded land exhibits a strong decrease in C-band VH and/or VV backscatter relative to both the immediate "
                "pre-event acquisition and the summer 2017 same-orbit multi-temporal median, occurring on low-slope terrain "
                "within plausible height above nearest drainage (HND < 10 m). Pre-existing water (rivers, lakes, reservoirs, "
                "canals, and ponds) is excluded by masking out pixels flagged in MERIT/Hydro/v1_0_1 (wat > 0), "
                "NASA/NASADEM_HGT/001 (swb > 0), or exhibiting persistent specular water backscatter in the pre-event scene."
            ),
            "limitations": (
                "C-band SAR backscatter attenuation primarily maps open floodwater; inundation beneath dense closed-canopy "
                "forests or within tightly spaced urban structures with radar shadow, layover, or double-bounce scattering "
                "may be under-detected. Wind-roughened water surfaces can experience elevated VV backscatter, which is "
                "mitigated by combining cross-polarized VH and co-polarized VV criteria."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }
    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
