"""核对六份 CSV 与本次运行记录、十二幅 TIFF 是否一致。"""

import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np

from download_gee import rasterio


def validate(root, report_name="run_KI.json"):
    root = Path(root)
    source = root / "reports" / report_name
    report = json.loads(source.read_text(encoding="utf-8"))
    results = root / "results"
    csv.field_size_limit(20000000)
    checks = []
    methods = [method for method in ("KI", "BO", "CD")
               if any(name.startswith(method + "_") for name in report["validation"]["rasters"])]
    for method in methods:
        prefix = f"Harris_W0_S1Only_{method}_OPTIMIZED_20170818_20170830"
        report_path, tiles_path = (results / (prefix + suffix + ".csv") for suffix in ("_report", "_tiles"))
        with report_path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        row = rows[0]
        summary = json.loads(row["report_json"])
        assert row["method"] == summary["method"] == method
        assert row["pre_date"] == report["pre_date"] and row["post_date"] == report["post_date"]
        assert row["algorithm_status"] == summary["algorithm_status"] == "OK"
        result = report["thresholds"][method]
        if method == "CD":
            assert float(row["cd_threshold_db"]) == result["cd"]["threshold"]
            assert float(row["post_water_threshold_db"]) == result["post_water_confirmation"]["threshold"]
            assert float(row["pre_water_exclusion_threshold_db"]) == result["pre_water_exclusion"]["threshold"]
            groups = [("pre_exclusion", result["pre_water_exclusion"]["nodes"]),
                      ("post_confirmation", result["post_water_confirmation"]["nodes"])]
        else:
            for role in ("pre", "post"):
                assert float(row[role + "_threshold_db"]) == result[role]["threshold"]
            groups = [(role, result[role]["nodes"]) for role in ("pre", "post")]
        for name, record in report["validation"]["rasters"].items():
            if not name.startswith(method + "_"):
                continue
            path = results / record["file"]
            assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
            with rasterio.open(path) as image:
                values, counts = np.unique(image.read(1), return_counts=True)
            observed = {str(int(value)): int(count) for value, count in zip(values, counts)}
            assert observed == record["counts"]
            output = name[len(method) + 1:]
            target = observed.get("1", 0)
            assert int(row[output + "_pixels"]) == summary["counts"][output + "_pixels"] == target
            assert int(row[output + "_classified_pixels"]) == observed.get("0", 0) + target
            assert int(row[output + "_unknown_pixels"]) == observed.get("2", 0)
            assert Decimal(row[output + "_area_km2"]) == Decimal(target) / Decimal(10000)
        with tiles_path.open(encoding="utf-8-sig", newline="") as handle:
            tiles = list(csv.DictReader(handle))
        expected = [(role, node) for role, nodes in groups for node in nodes]
        assert len(tiles) == len(expected)
        assert len({(row["date_role"], row["id"]) for row in tiles}) == len(tiles)
        for tile, (role, node) in zip(tiles, expected):
            assert tile["method"] == method and tile["date_role"] == role
            assert [float(tile[key]) for key in ("xmin", "ymin", "xmax", "ymax")] == node["bounds"]
            for key, expected_value in node.items():
                if key == "bounds":
                    continue
                actual_value = tile[key]
                if expected_value is None:
                    assert actual_value == ""
                elif isinstance(expected_value, bool):
                    assert actual_value == str(expected_value).lower()
                elif isinstance(expected_value, (int, float)):
                    assert float(actual_value) == expected_value
                else:
                    assert actual_value == expected_value
        checks.append({"method": method, "status": "PASS", "report_rows": 1, "tiles_rows": len(tiles),
                       "thresholds_match": True, "areas_match_tif_pixels": True, "all_node_fields_match": True})
    result = {"status": "PASS", "csv_files": len(methods) * 2, "tifs_verified": len(report["validation"]["rasters"]),
              "source_report": "reports/" + report_name, "methods": checks}
    (root / ("validation/csv_" + Path(report_name).stem + ".json")).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(validate(Path(__file__).resolve().parent), indent=2))
