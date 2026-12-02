from __future__ import annotations

import json
from pathlib import Path

import runner_io_open


def main() -> None:
    # 1. Initialize Earth Engine and retrieve county mask via runner helper first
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
    win_geom = ee.Geometry.Rectangle([xmin, ymin, xmax, ymax], crs, False)

    pre_id = task["pre_id"]
    post_id = task["post_id"]

    pre = ee.Image(pre_id).select(["VV", "VH"])
    post = ee.Image(post_id).select(["VV", "VH"])

    # 2. Multi-temporal pre-event baseline from same-orbit descending S1 scenes (May-Aug 2017)
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(win_geom)
        .filterDate("2017-05-01", "2017-08-24")
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.eq("orbitProperties_pass", "DESCENDING"))
        .filter(ee.Filter.eq("relativeOrbitNumber_start", 143))
        .select(["VV", "VH"])
    )
    base_med = s1_col.median()

    # 3. Speckle filtering at native ~20 m scale (2-pixel circular kernel)
    post_s = post.focal_mean(2, "circle", "pixels")
    pre_s = pre.focal_mean(2, "circle", "pixels")
    base_s = base_med.focal_mean(2, "circle", "pixels")

    post_vv = post_s.select("VV")
    post_vh = post_s.select("VH")
    pre_vv = pre_s.select("VV")
    pre_vh = pre_s.select("VH")
    base_vv = base_s.select("VV")
    base_vh = base_s.select("VH")

    dvv_pre = post_vv.subtract(pre_vv)
    dvh_pre = post_vh.subtract(pre_vh)
    dvv_base = post_vv.subtract(base_vv)
    dvh_base = post_vh.subtract(base_vh)

    # 4. Permitted hydro-topographic datasets
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    nasadem = ee.Image("NASA/NASADEM_HGT/001")
    hnd = merit.select("hnd")

    # 5. Pre-existing water mask (excluded from flood)
    sar_water = (
        base_vh.lt(-21.2).And(base_vv.lt(-15.0))
    ).Or(
        pre_vh.lt(-21.2).And(pre_vv.lt(-15.2)).And(base_vh.lt(-19.8))
    )

    coarse_water = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
    dry_bank_inundated = (
        base_vh.gt(-18.5)
        .And(pre_vh.gt(-18.5))
        .And(base_vv.gt(-12.5))
        .And(pre_vv.gt(-12.5))
        .And(dvh_base.lt(-4.0))
        .And(dvh_pre.lt(-4.0))
        .And(post_vh.lt(-20.2))
    )
    perm_water = sar_water.Or(coarse_water.And(dry_bank_inundated.Not()))

    # 6. Flood detection on non-permanent-water land conditioned on HND
    cond_vh = (
        hnd.lt(10.0)
        .And(post_vh.lt(-20.0))
        .And(dvh_base.lt(-2.8))
        .And(dvh_pre.lt(-2.3))
    )
    cond_vv = (
        hnd.lt(10.0)
        .And(post_vv.lt(-13.8))
        .And(post_vh.lt(-18.5))
        .And(dvv_base.lt(-2.8))
        .And(dvv_pre.lt(-2.3))
    )
    cond_low_hnd = hnd.lt(4.5).And(
        post_vh.lt(-19.2)
        .And(dvh_base.lt(-2.4))
        .And(dvh_pre.lt(-2.0))
        .And(dvv_base.lt(-1.0))
        .Or(post_vh.lt(-18.8).And(dvh_base.lt(-3.3)).And(dvh_pre.lt(-2.8)))
    )

    is_flood = (
        perm_water.Not()
        .And(cond_vh.Or(cond_vv).Or(cond_low_hnd))
    )

    flood_binary = (
        ee.Image(0)
        .where(is_flood, 1)
        .updateMask(county_mask)
        .rename("flood")
        .toUint8()
    )

    receipt = runner_io_open.save_raster(flood_binary, "flood")

    result = {
        "status": "OK",
        "method": {
            "family": "Multi-temporal dual-polarization SAR change detection with hydro-topographic conditioning",
            "datasets": "COPERNICUS/S1_GRD, MERIT/Hydro/v1_0_1, NASA/NASADEM_HGT/001, county_mask",
            "scenes": (
                f"Post-event: {post_id}; Immediate pre-event: {pre_id}; "
                "Pre-event baseline: 19 descending relative-orbit-143 IW GRDH scenes from 2017-05-01 to 2017-08-18"
            ),
            "assumptions": (
                "Open floodwater causes a substantial decrease in C-band SAR backscatter (VH and VV) relative to both "
                "the immediate pre-event scene and the multi-temporal pre-event median, concentrated within low "
                "Height-Above-Nearest-Drainage (HND) terrain. Pre-existing water is excluded (classified as 0) by "
                "combining persistent low-backscatter water signatures in pre-event Sentinel-1 imagery with MERIT/Hydro "
                "(wat) and NASADEM (swb) water masks, while allowing coarse water-mask boundary pixels that were clearly "
                "dry land in pre-event SAR and experienced a >4 dB post-event drop to be mapped as flooded shoreline."
            ),
            "limitations": (
                "C-band SAR can under-detect inundation beneath dense forest canopies or in dense urban areas where "
                "double-bounce scattering or radar shadow/layover occurs; wind roughening on open water can also elevate "
                "VV backscatter, which is mitigated here by combining VH and VV change thresholds with HND constraints."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }

    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
