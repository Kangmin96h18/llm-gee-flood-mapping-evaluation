"""Harris_W0：导出与同次 TIFF 对应的阈值、面积和分块 CSV。"""

import argparse
import csv
import hashlib
import json
import os
from decimal import Decimal
from pathlib import Path


def compact_result(value):
    if isinstance(value, dict):
        return {key: compact_result(item) for key, item in value.items()
                if key not in ("nodes", "selected_nodes")}
    if isinstance(value, list):
        return [compact_result(item) for item in value]
    return value


def node_groups(report, method):
    result = report["thresholds"][method]
    if method == "CD":
        return [("pre_exclusion", result["pre_water_exclusion"]), ("post_confirmation", result["post_water_confirmation"])]
    return [(role, result[role]) for role in ("pre", "post")]


def method_status(report, method):
    result = report["thresholds"][method]
    if method == "CD":
        return result["status"]
    return "OK" if all(result[role]["status"] == "OK" for role in ("pre", "post")) else "NO_THRESHOLD"


def write_csv(path, rows, columns):
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: str(value).lower() if isinstance(value, bool) else value
                             for key, value in row.items()})
    os.replace(temporary, path)


def report_row(report, method, rasters, source_report):
    result = compact_result(report["thresholds"][method])
    status = method_status(report, method)
    if method != "CD":
        result = dict(status=status, **result)
    counts, areas = {}, {}
    for name, raster in rasters.items():
        output = name[len(method) + 1:]
        values = raster["counts"]
        counts[output + "_pixels"] = values.get("1", 0)
        counts[output + "_classified_pixels"] = values.get("0", 0) + values.get("1", 0)
        counts[output + "_unknown_pixels"] = values.get("2", 0)
        areas[output + "_area_km2"] = float(Decimal(values.get("1", 0)) / Decimal(10000))
    for role, pixels in report["filter_fallback_pixels"].items():
        counts[role + "_filter_fallback_pixels"] = pixels
    summary = {
        "method": method, "mode": report["mode"], "algorithm_status": status,
        "pre_date": report["pre_date"], "post_date": report["post_date"],
        "config": {key: report[key] for key in ("project", "pre_id", "post_id", "crs", "transform", "width", "height", "bounds", "county_asset_id", "requested_county_asset_id")},
        "filter": "Refined Lee 7x7, linear power -> dB",
        "cleanup": "8-neighbor components; remove size<8; no hole filling",
        "counts": counts, "areas_km2": areas, "statistics_error": None,
        "km2_per_pixel": 0.0001, "result": result, "export_state": report["status"],
        "expected_rasters": [raster["file"] for raster in rasters.values()],
        "raster_sha256": {raster["file"]: raster["sha256"] for raster in rasters.values()},
        "completed_at_utc": report["completed_at_utc"],
        "source_report": source_report, "csv_origin": "same_run_python_json",
    }
    summary.update(data_policy=report["data_policy"], input_sources=report["input_sources"], ancillary_water_sources=[], study_area="Harris", window_id="W0", county_source_check=report["county_source_check"])
    row = {"study_area": "Harris", "window_id": "W0", "method": method, "mode": report["mode"], "algorithm_status": status,
           "report_json": json.dumps(summary, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
           "pre_date": report["pre_date"], "post_date": report["post_date"],
           "crs": report["crs"], "pixel_size_m": 10, "width": report["width"], "height": report["height"],
           "county_pixels": report["county_pixels"], "source_report": source_report,
           "source_run_completed_at_utc": report["completed_at_utc"], "csv_origin": "same_run_python_json"}
    if method == "CD":
        cd = result["cd"]
        confirmation = result["post_water_confirmation"]
        exclusion = result["pre_water_exclusion"]
        row.update(pre_water_exclusion_threshold_db=exclusion["threshold"],
                   pre_exclusion_selected_count=exclusion.get("selected_count", 0),
                   pre_exclusion_examined_nodes=exclusion.get("examined_nodes", 0), cd_threshold_db=cd["threshold"], cd_mean_db=cd["mean"], cd_std_db=cd["std"],
                   cd_valid_pixels=cd["n"], cd_sum_d=cd["sum_d"], cd_sum_d2=cd["sum_d2"],
                   post_water_threshold_db=confirmation["threshold"],
                   post_confirmation_selected_count=confirmation.get("selected_count", 0),
                   post_confirmation_examined_nodes=confirmation.get("examined_nodes", 0))
    else:
        for role in ("pre", "post"):
            value = result[role]
            row[role + "_threshold_db"] = value["threshold"]
            row[role + "_selected_count"] = value.get("selected_count", 0)
            row[role + "_examined_nodes"] = value["examined_nodes"]
            if "quality_selected_count" in value:
                row[role + "_quality_selected_count"] = value["quality_selected_count"]
    row.update(counts)
    row.update({name: format(Decimal(counts[name.replace("_area_km2", "_pixels")]) / Decimal(10000), ".4f")
                for name in areas})
    return row


def export_run_csv(report, destination, source_report="reports/run_ALL.json"):
    if report["status"] != "DOWNLOADED_AND_VERIFIED" or report["validation"]["status"] != "PASS":
        raise ValueError("CSV export requires a completed, verified run")
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    all_rasters = report["validation"]["rasters"]
    for raster in all_rasters.values():
        path = destination / raster["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != raster["sha256"]:
            raise ValueError(f"TIFF does not match this run: {path.name}")
    files = []
    for method in ("KI", "BO", "CD"):
        rasters = {name: value for name, value in all_rasters.items() if name.startswith(method + "_")}
        if not rasters:
            continue
        prefix = f"Harris_W0_S1Only_{method}_{report['mode']}_{report['pre_date'].replace('-', '')}_{report['post_date'].replace('-', '')}"
        row = report_row(report, method, rasters, source_report)
        report_path = destination / (prefix + "_report.csv")
        write_csv(report_path, [row], list(row))
        records = []
        for role, result in node_groups(report, method):
            for node in result.get("nodes", []):
                record = {"method": method, "date_role": role}
                record.update({key: value for key, value in node.items() if key != "bounds"})
                record.update(dict(zip(("xmin", "ymin", "xmax", "ymax"), node["bounds"])))
                records.append(record)
        columns = ["method", "date_role", "id", "parent", "depth", "size_m", "valid_pixels", "county_pixels",
                   "selected", "state", "reason", "threshold", "threshold_status", "quality_ok", "ad", "bc", "sr",
                   "accepted", "bmax", "xmin", "ymin", "xmax", "ymax"]
        columns.extend(key for key in dict.fromkeys(key for record in records for key in record) if key not in columns)
        tiles_path = destination / (prefix + "_tiles.csv")
        write_csv(tiles_path, records, columns)
        files.extend([{"file": report_path.name, "kind": "report", "method": method, "rows": 1},
                      {"file": tiles_path.name, "kind": "tiles", "method": method, "rows": len(records)}])
    return files


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=root / "reports/run_ALL.json")
    parser.add_argument("--output", type=Path, default=root / "results")
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    files = export_run_csv(report, args.output, "reports/" + args.report.name)
    print(json.dumps(files, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
