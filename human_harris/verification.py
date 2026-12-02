"""检查 GEE 下载结果的网格、像元编码与分类、清理规则。"""

import hashlib
import json

import ee
import numpy as np
import rasterio
from scipy import ndimage

from config import BOUNDS, CRS, HEIGHT, MIN_COMPONENT, TRANSFORM, WIDTH
from gee_processing import window


def bounds_slice(bounds):
    xmin, ymin, xmax, ymax = bounds
    r0, r1 = max(0, int((TRANSFORM[5] - ymax) / 10)), min(HEIGHT, int((TRANSFORM[5] - ymin) / 10))
    c0, c1 = max(0, int((xmin - TRANSFORM[2]) / 10)), min(WIDTH, int((xmax - TRANSFORM[2]) / 10))
    return np.s_[r0:r1, c0:c1]


def crosscheck_cloud(inputs, arrays):
    samples = [BOUNDS, [70000, 768000, 71000, 769000], [50000, 760000, 51250, 761250]]
    features = ee.FeatureCollection([
        ee.Feature(ee.Geometry.Rectangle(bounds, ee.Projection(CRS), False), {"sample": i})
        for i, bounds in enumerate(samples)
    ])
    reducer = (ee.Reducer.fixedHistogram(-40, 10, 256, False).unweighted().setOutputs(["histogram"])
               .combine(ee.Reducer.count().unweighted().setOutputs(["valid_pixels"]), sharedInputs=True))
    cloud_stack = (inputs["pre"].updateMask(inputs["county"]).rename("pre")
                   .addBands(inputs["post"].updateMask(inputs["county"]).rename("post"))
                   .addBands(inputs["county"].rename("county")))
    cloud = cloud_stack.reduceRegions(collection=features, reducer=reducer, crs=CRS,
                                     crsTransform=TRANSFORM, tileScale=4, maxPixelsPerRegion=100000000).getInfo()
    verified = []
    for feature in cloud["features"]:
        props = feature["properties"]
        index = int(props["sample"])
        region = bounds_slice(samples[index])
        county = arrays["county"][region] == 1
        assert int(props["county_valid_pixels"] or 0) == int(county.sum())
        for role in ("pre", "post"):
            selected = arrays[role][region]
            valid = np.isfinite(selected) & county
            vals = selected[valid]
            hist = np.histogram(vals[(vals >= -40) & (vals < 10)], bins=np.linspace(-40, 10, 257))[0]
            cloud_hist = props[role + "_histogram"]
            observed = np.array(cloud_hist)[:, 1] if cloud_hist else np.zeros(256)
            assert np.array_equal(hist, observed), f"Histogram mismatch: sample {index}, {role}"
            assert int(props[role + "_valid_pixels"] or 0) == int(valid.sum())
        verified.append({"bounds": samples[index], "histogram_and_pixel_counts": "PASS"})
    return {"status": "PASS", "samples": verified}


def crosscheck_cd(inputs, arrays):
    difference = inputs["post"].toDouble().subtract(inputs["pre"].toDouble()).updateMask(inputs["county"])
    values = difference.rename("n").addBands(difference.rename("sum_d")).addBands(difference.pow(2).rename("sum_d2"))
    stats_reducer = (ee.Reducer.count().unweighted().setOutputs(["n"])
                     .combine(ee.Reducer.sum().unweighted().setOutputs(["sum_d"]), sharedInputs=False)
                     .combine(ee.Reducer.sum().unweighted().setOutputs(["sum_d2"]), sharedInputs=False))
    stats = values.reduceRegion(reducer=stats_reducer, geometry=window(), crs=CRS,
                                crsTransform=TRANSFORM, maxPixels=100000000, tileScale=4, bestEffort=False).getInfo()
    comparison = compare_cd_stats(arrays, stats)
    return {"status": "PASS", "cd_cloud_stats": stats, "cd_comparison": comparison}



def compare_cd_stats(arrays, cloud):
    valid = (arrays["county"] == 1) & np.isfinite(arrays["pre"]) & np.isfinite(arrays["post"])
    differences = arrays["post"][valid] - arrays["pre"][valid]
    local = {"n": int(differences.size), "sum_d": float(differences.sum()),
             "sum_d2": float(np.sum(differences * differences))}
    assert local["n"] == int(cloud["n"] or 0), "CD valid count mismatch"
    for key in ("sum_d", "sum_d2"):
        assert np.isclose(local[key], cloud[key] or 0, rtol=1e-11, atol=1e-7), f"CD {key} mismatch"
    return {"status": "PASS", "local_stats": local,
            "absolute_differences": {key: abs(local[key] - (cloud[key] or 0)) for key in local}}


def expected_rasters(arrays, results, methods=("KI",)):
    county = arrays["county"] == 1
    pre, post = arrays["pre"], arrays["post"]
    pre_valid, post_valid = np.isfinite(pre), np.isfinite(post)
    joint = county & pre_valid & post_valid

    def encode(binary, valid):
        return np.where(county, np.where(valid, binary.astype(np.uint8), 2), 255).astype(np.uint8)

    def clean(encoded):
        labels, _ = ndimage.label(encoded == 1, structure=np.ones((3, 3)))
        counts = np.bincount(labels.ravel())
        result = encoded.copy()
        result[(encoded == 1) & (counts[labels] < MIN_COMPONENT)] = 0
        return result

    for method in methods:
        if method in ("KI", "BO"):
            masks = {}
            successful = True
            for role, source, valid in (("pre", pre, pre_valid), ("post", post, post_valid)):
                result = results[method][role]
                success = result["status"] == "OK"
                successful &= success
                masks[role] = source < result["threshold"] if success else np.zeros(county.shape, bool)
                yield method + "_" + role + "_water", encode(masks[role], valid & success)
            raw = encode(masks["post"] & ~masks["pre"], joint & successful)
            yield method + "_flood_raw", raw
            yield method + "_flood_clean", clean(raw)
        else:
            cd = results["CD"]["cd"]
            confirmation = results["CD"]["post_water_confirmation"]
            difference = post - pre
            success = cd["status"] == "OK"
            candidate = ((difference < cd["threshold"]) & (difference < 0)
                         if success else np.zeros(county.shape, bool))
            raw = encode(candidate, joint & success)
            yield "CD_cd_candidate_raw", raw
            yield "CD_cd_candidate_clean", clean(raw)
            pre_exclusion = results["CD"]["pre_water_exclusion"]
            confirmed_success = success and confirmation["status"] == "OK" and pre_exclusion["status"] == "OK"
            confirmed = (candidate & (post < confirmation["threshold"]) & ~(pre < pre_exclusion["threshold"])) if confirmed_success else np.zeros(county.shape, bool)
            raw = encode(confirmed, joint & confirmed_success)
            yield "CD_cd_confirmed_raw", raw
            yield "CD_cd_confirmed_clean", clean(raw)


def verify_outputs(paths, arrays, results, methods=("KI",)):
    records = {}
    for name, expected in expected_rasters(arrays, results, methods):
        path = paths[name]
        with rasterio.open(path) as source:
            assert source.shape == (HEIGHT, WIDTH)
            assert list(source.transform)[:6] == TRANSFORM
            assert source.crs.to_string() == CRS and source.nodata == 255
            assert source.count == 1 and source.dtypes == ("uint8",)
            pixels = source.read(1)
            difference = int(np.count_nonzero(pixels != expected))
            assert difference == 0, f"{name}: {difference} unexpected pixels"
            values, counts = np.unique(pixels, return_counts=True)
        count_dict = {str(int(value)): int(count) for value, count in zip(values, counts)}
        records[name] = {"file": path.name, "status": "PASS", "different_pixels_from_independent_check": 0,
                         "counts": count_dict, "target_area_km2": count_dict.get("1", 0) * 0.0001,
                         "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
        print(f"verified {name}: {count_dict.get('1', 0)} target pixels", flush=True)
    return {"status": "PASS", "raster_count": len(records), "rasters": records}
