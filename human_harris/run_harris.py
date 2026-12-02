"""Harris W0：仅使用 2017-08-18 与 2017-08-30 两景 Sentinel-1 及县界，Refined Lee 去斑后运行 KI、BO、CD。
KI 四叉树阈值普通平均；BO 自适应分块；CD 负变化、水体确认及灾前水体排除。
三个算法的 TIFF、report CSV、tiles CSV 统一保存到 results。
"""

import argparse
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import ee
import numpy as np

from additional_thresholds import change_stats, choose_bo
from config import BOUNDS, COUNTY_ID, CRS, HEIGHT, POST_ID, PRE_ID, PROJECT, REQUESTED_COUNTY_ID, TRANSFORM, WIDTH
from download_gee import assemble_outputs, download_stack, load_inputs
from export_csv import export_run_csv
from gee_processing import build_inputs, build_outputs, input_stack
from thresholds import choose_ki
from source_audit import audit_graph
from validate_csv import validate
from verification import compare_cd_stats, crosscheck_cd, crosscheck_cloud, verify_outputs


ROOT = Path(__file__).resolve().parent
INPUT_NAMES = ["pre", "post", "county", "pre_fallback", "post_fallback"]


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")

def calculate_ki(arrays):
    provenance = {
        "input_manifest_sha256": hashlib.sha256((ROOT / "cache/inputs/manifest.json").read_bytes()).hexdigest(),
        "thresholds_code_sha256": hashlib.sha256((ROOT / "thresholds.py").read_bytes()).hexdigest(),
        "config_code_sha256": hashlib.sha256((ROOT / "config.py").read_bytes()).hexdigest(),
    }
    results = {"KI": {}}
    for role in ("pre", "post"):
        path = ROOT / "reports" / f"KI_{role}_threshold.json"
        cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        print(f"Calculating KI {role}", flush=True)
        result = cached if cached.get("provenance") == provenance else choose_ki(arrays[role], arrays["county"] == 1)
        result["provenance"] = provenance
        results["KI"][role] = result
        save_json(path, result)
        print(f"KI {role}: {result['status']}; threshold={result['threshold']}; usable_tiles={result['selected_count']}", flush=True)
    return results


def fingerprint(*files):
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}


def calculate_results(arrays, methods):
    results = calculate_ki(arrays) if "KI" in methods else {}
    if "BO" in methods or "CD" in methods:
        results["BO"] = {}
        provenance = fingerprint("cache/inputs/manifest.json", "additional_thresholds.py", "thresholds.py", "config.py")
        for role in ("pre", "post"):
            path = ROOT / "reports" / f"BO_{role}_threshold.json"
            cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            result = cached if cached.get("provenance") == provenance else choose_bo(arrays[role], arrays["county"] == 1)
            result["provenance"] = provenance
            results["BO"][role] = result
            save_json(path, result)
            print(f"BO {role}: {result['status']}; threshold={result['threshold']}; tiles={result['selected_count']}", flush=True)
    if "CD" in methods:
        cd = change_stats(arrays["pre"], arrays["post"], arrays["county"] == 1)
        pre, post = results["BO"]["pre"], results["BO"]["post"]
        status = cd["status"] if cd["status"] != "OK" else "OK" if pre["status"] == post["status"] == "OK" else "PARTIAL_NO_WATER_THRESHOLD"
        results["CD"] = {"status": status, "cd": cd, "pre_water_exclusion": pre, "post_water_confirmation": post,
                         "candidate_rule": "D < mean(D)-1.5*population_std(D) AND D < 0",
                         "confirmed_rule": "candidate AND post_VV < BO_post_threshold AND NOT(pre_VV < BO_pre_threshold)"}
    return results


def execute(method, workers):
    started = time.monotonic()
    methods = ["KI", "BO", "CD"] if method == "ALL" else [method]
    ee.Initialize(project=PROJECT)
    ee.data.setDeadline(300000)
    inputs = build_inputs()
    save_json(ROOT / "validation/source_audit_inputs.json", audit_graph(input_stack(inputs)))
    tiles = download_stack(input_stack(inputs), INPUT_NAMES, ROOT / "cache/inputs", "inputs", workers)
    arrays = load_inputs(tiles)
    if not np.array_equal(arrays["county"], np.load(ROOT / "validation/verified_w0_county.npz")["county"]):
        raise ValueError("County differs from the verified W0 mask")
    results = calculate_results(arrays, methods)
    stamp = fingerprint("cache/inputs/manifest.json", "verification.py", "config.py")
    for name, checker in [("histograms", crosscheck_cloud)] + ([("cd", crosscheck_cd)] if "CD" in methods else []):
        path = ROOT / "validation" / f"cloud_{name}_all.json"
        cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        cloud = cached if cached.get("status") == "PASS" and cached.get("provenance") == stamp else checker(inputs, arrays)
        cloud["provenance"] = stamp
        save_json(path, cloud)
        if name == "cd" and results["CD"]["cd"]["status"] == "OK":
            compare_cd_stats(arrays, cloud["cd_cloud_stats"])
            stats = cloud["cd_cloud_stats"]
            mean = stats["sum_d"] / stats["n"]
            std = math.sqrt(max(stats["sum_d2"] / stats["n"] - mean * mean, 0))
            threshold = mean - 1.5 * std
            local = results["CD"]["cd"]["threshold"]
            if abs(threshold - local) > 1e-10:
                raise ValueError("Local and cloud CD thresholds differ")
            results["CD"]["cd"].update(stats, mean=mean, std=std, threshold=threshold,
                                         local_threshold=local, statistics_source="GEE full-window reduction")
            print(f"CD threshold: {threshold}", flush=True)
    paths = {}
    needed = methods
    if needed:
        output = build_outputs(inputs, results, needed)
        names = list(output)
        image = ee.Image.cat([output[name] for name in names])
        save_json(ROOT / "validation" / f"source_audit_outputs_{method}.json", audit_graph(image))
        cache = ROOT / "cache" / ("outputs_added_" + "_".join(needed))
        downloaded = download_stack(image, names, cache, "outputs", workers)
        paths.update(assemble_outputs(downloaded, names, ROOT / "results"))
    validation = verify_outputs(paths, arrays, results, methods)
    save_json(ROOT / "validation" / f"rasters_{method}.json", validation)
    county_pixels = int((arrays["county"] == 1).sum())
    report = {
        "status": "DOWNLOADED_AND_VERIFIED", "data_policy": "S1_SCENES_AND_COUNTY_ONLY", "input_sources": [PRE_ID, POST_ID, COUNTY_ID], "ancillary_water_sources": [], "study_area": "Harris", "window_id": "W0", "method": method, "mode": "OPTIMIZED",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(), "elapsed_seconds": round(time.monotonic() - started, 2),
        "project": PROJECT, "pre_id": PRE_ID, "post_id": POST_ID, "pre_date": "2017-08-18", "post_date": "2017-08-30",
        "post_acquisition_utc": "2017-08-30T12:22:03Z", "crs": CRS, "transform": TRANSFORM, "bounds": BOUNDS,
        "width": WIDTH, "height": HEIGHT, "county_asset_id": COUNTY_ID, "requested_county_asset_id": REQUESTED_COUNTY_ID,
        "county_asset_band": "b1", "county_pixels": county_pixels, "county_area_km2": county_pixels / 10000,
        "county_source_check": json.loads((ROOT / "validation/county_source_check.json").read_text(encoding="utf-8")),
        "filter_fallback_pixels": {role: int(((arrays[role + "_fallback"] == 1) & (arrays["county"] == 1)).sum()) for role in ("pre", "post")},
        "thresholds": results, "validation": validation,
    }
    report["csv_files"] = export_run_csv(report, ROOT / "results", f"reports/run_{method}.json")
    return report


def main(default_method="ALL"):
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("ALL", "KI", "BO", "CD"), default=default_method)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), default=3)
    args = parser.parse_args()
    path = ROOT / "reports" / f"run_{args.method}.json"
    state = {"status": "RUNNING", "method": args.method, "started_at_utc": datetime.now(timezone.utc).isoformat()}
    save_json(path, state)
    try:
        report = execute(args.method, args.workers)
        save_json(path, report)
        validate(ROOT, path.name)
    except BaseException as error:
        save_json(path, dict(state, status="FAILED", error_type=type(error).__name__))
        raise
    print("DOWNLOADED_AND_VERIFIED", len(report["validation"]["rasters"]), "TIFFs", len(report["csv_files"]), "CSVs", flush=True)


if __name__ == "__main__":
    main()
