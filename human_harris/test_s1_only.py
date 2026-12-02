"""检查仅两景 Sentinel-1 的数据来源、水体排除、未知像元及小斑块处理。"""

import json
import unittest

import numpy as np

from config import BOUNDS, COUNTY_ID, POST_ID, PRE_ID, TRANSFORM
from source_audit import audit_graph
from thresholds import mean_ki_threshold
from verification import expected_rasters


class Graph:
    def __init__(self, identifiers):
        self.identifiers = identifiers

    def serialize(self):
        return json.dumps({"values": {str(i): {"functionInvocationValue": {"functionName": "Image.load",
                          "arguments": {"id": {"constantValue": asset}}}} for i, asset in enumerate(self.identifiers)}})


class S1OnlyTests(unittest.TestCase):
    def test_w0_grid(self):
        self.assertEqual(TRANSFORM, [10, 0, 49850, 0, -10, 788420])
        self.assertEqual(BOUNDS, [49850, 747460, 90810, 788420])

    def test_three_allowed_sources_only(self):
        self.assertEqual(audit_graph(Graph([PRE_ID, POST_ID, COUNTY_ID]))["status"], "PASS")
        with self.assertRaises(ValueError):
            audit_graph(Graph([PRE_ID, POST_ID, COUNTY_ID, "external/water_map"]))

    def test_ki_average_is_unweighted(self):
        valid = {"quality_ok": True, "threshold_status": "OK"}
        result = mean_ki_threshold([dict(valid, threshold=-20, valid_pixels=100), dict(valid, threshold=-10, valid_pixels=90000)])
        self.assertEqual(result["threshold"], -15)

    def test_water_change_uses_only_scene_availability(self):
        arrays = {"pre": np.array([[-25., -10., np.nan, -10.]]),
                  "post": np.array([[-27., -27., -27., -27.]]), "county": np.array([[1, 1, 1, 0]], np.uint8)}
        water = {"status": "OK", "threshold": -18}
        results = {"KI": {"pre": water, "post": water}, "BO": {"pre": water, "post": water}}
        output = dict(expected_rasters(arrays, results, ("KI", "BO")))
        np.testing.assert_array_equal(output["KI_flood_raw"], [[0, 1, 2, 255]])
        np.testing.assert_array_equal(output["BO_flood_raw"], [[0, 1, 2, 255]])

    def test_cd_final_excludes_pre_water(self):
        arrays = {"pre": np.array([[-20., -12., -5., -18.]]), "post": np.array([[-25., -25., -16., -25.]]),
                  "county": np.ones((1, 4), np.uint8)}
        water = {"status": "OK", "threshold": -18}
        results = {"CD": {"cd": {"status": "OK", "threshold": -1},
                          "pre_water_exclusion": water, "post_water_confirmation": water}}
        output = dict(expected_rasters(arrays, results, ("CD",)))
        np.testing.assert_array_equal(output["CD_cd_candidate_raw"], [[1, 1, 1, 1]])
        np.testing.assert_array_equal(output["CD_cd_confirmed_raw"], [[0, 1, 0, 1]])

    def test_cleanup_preserves_eight_pixels(self):
        arrays = {"pre": np.full((6, 12), -10.), "post": np.full((6, 12), -10.), "county": np.ones((6, 12), np.uint8)}
        arrays["post"][1, :7] = -25
        arrays["post"][4, :8] = -25
        water = {"status": "OK", "threshold": -18}
        output = dict(expected_rasters(arrays, {"KI": {"pre": water, "post": water}}))
        self.assertTrue(np.all(output["KI_flood_clean"][1, :7] == 0))
        self.assertTrue(np.all(output["KI_flood_clean"][4, :8] == 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
