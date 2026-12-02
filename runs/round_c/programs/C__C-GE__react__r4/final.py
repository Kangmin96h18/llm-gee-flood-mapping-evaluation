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
    pre_id = task["pre_id"]
    post_id = task["post_id"]

    pre = ee.Image(pre_id)
    post = ee.Image(post_id)

    # 2. Combine pre-event and post-event dual-pol bands in float32 and apply
    # a single lightweight 3x3 boxcar filter to suppress SAR speckle tractably
    s1 = (
        ee.Image.cat([
            post.select(["VV", "VH"]).rename(["post_vv", "post_vh"]),
            pre.select(["VV", "VH"]).rename(["pre_vv", "pre_vh"]),
        ])
        .toFloat()
        .focal_mean(1, "square", "pixels")
    )

    post_vv = s1.select("post_vv")
    post_vh = s1.select("post_vh")
    pre_vv = s1.select("pre_vv")
    pre_vh = s1.select("pre_vh")

    dvv = post_vv.subtract(pre_vv)
    dvh = post_vh.subtract(pre_vh)

    # 3. Permitted hydro-topographic datasets
    merit = ee.Image("MERIT/Hydro/v1_0_1")
    nasadem = ee.Image("NASA/NASADEM_HGT/001")
    hnd = merit.select("hnd")

    # 4. Pre-existing water identification (assigned 0, not flood)
    sar_water = pre_vh.lt(-21.2).And(pre_vv.lt(-15.2))
    coarse_water = merit.select("wat").gt(0).Or(nasadem.select("swb").gt(0))
    dry_bank_inundated = (
        pre_vh.gt(-18.5)
        .And(pre_vv.gt(-12.5))
        .And(dvh.lt(-4.2))
        .And(post_vh.lt(-20.5))
    )
    perm_water = sar_water.Or(coarse_water.And(dry_bank_inundated.Not()))

    # 5. Flood classification on non-water land conditioned on HND
    cond_vh = hnd.lt(10.0).And(post_vh.lt(-20.2)).And(dvh.lt(-3.2))
    cond_vv = (
        hnd.lt(10.0)
        .And(post_vv.lt(-14.0))
        .And(post_vh.lt(-18.8))
        .And(dvv.lt(-3.2))
    )
    cond_low_hnd = (
        hnd.lt(4.5)
        .And(post_vh.lt(-19.4))
        .And(dvh.lt(-2.7))
        .And(dvv.lt(-1.5))
    )

    is_flood = perm_water.Not().And(cond_vh.Or(cond_vv).Or(cond_low_hnd))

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
            "family": "Dual-polarization SAR bi-temporal change detection with hydro-topographic conditioning",
            "datasets": "COPERNICUS/S1_GRD, MERIT/Hydro/v1_0_1, NASA/NASADEM_HGT/001, county_mask",
            "scenes": f"Post-event: {post_id}; Pre-event: {pre_id}",
            "assumptions": (
                "Open floodwater causes specular reflection and a pronounced drop in C-band SAR VV and VH "
                "backscatter between the pre-event (2017-08-18) and post-event (2017-08-30) acquisitions within "
                "low Height-Above-Nearest-Drainage (HND) terrain. Pre-existing water is excluded (classified as 0) "
                "by combining low-backscatter water signatures in the pre-event Sentinel-1 scene with MERIT/Hydro "
                "(wat) and NASADEM (swb) water body masks, while allowing coarse water-mask boundary pixels that "
                "were clearly dry in pre-event SAR and experienced a >4.2 dB drop to be mapped as flooded shoreline."
            ),
            "limitations": (
                "C-band SAR may under-detect flooding beneath dense forest canopy or in dense urban street canyons "
                "affected by radar shadow, layover, or double-bounce scattering; wind roughening on open water can "
                "also reduce VV contrast, which is mitigated here by combining VH and VV thresholds with HND."
            ),
        },
        "outputs": {
            "flood": receipt,
        },
    }

    Path("result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
