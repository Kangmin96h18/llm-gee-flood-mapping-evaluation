"""Output contracts for L1 tasks other than Kittler (schema and comparison per algorithm).

The Kittler contract stays in l1.py unchanged; l1.contract_for() dispatches by the
`contract` field of task.json / hidden_tests.json (default "kittler").
"""

from __future__ import annotations

import math
from typing import Any


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _field_errors(result: Any, fields: tuple[str, ...]) -> list[str]:
    if not isinstance(result, dict):
        return ["result.json must contain a JSON object"]
    keys, errors = set(result), []
    if keys != set(fields):
        missing, extra = set(fields) - keys, keys - set(fields)
        if missing:
            errors.append(f"missing fields: {sorted(missing)}")
        if extra:
            errors.append(f"unexpected fields: {sorted(extra)}")
    return errors


# ---------------------------------------------------------------- Bmax-Otsu
class BmaxOtsu:
    FIELDS = ("status", "tile_bmax", "selected_tiles", "split_index", "threshold", "criterion")
    STATUSES = ("OK", "NO_BIMODAL_TILE", "INVALID_INPUT")

    def schema_errors(self, result: Any, data: dict | None) -> list[str]:
        errors = _field_errors(result, self.FIELDS)
        if errors and not isinstance(result, dict):
            return errors
        status = result.get("status")
        if status not in self.STATUSES:
            return errors + [f"status must be one of {list(self.STATUSES)}, got {status!r}"]
        bm, sel = result.get("tile_bmax"), result.get("selected_tiles")
        split, thr, crit = result.get("split_index"), result.get("threshold"), result.get("criterion")
        if status == "INVALID_INPUT":
            for name in self.FIELDS[1:]:
                if result.get(name) is not None:
                    errors.append(f"{name} must be null when status is INVALID_INPUT")
            return errors
        n_tiles = len(data["tiles"]) if data else None
        if not isinstance(bm, list) or (n_tiles is not None and len(bm) != n_tiles):
            errors.append("tile_bmax must be a list with one entry per tile")
        elif not all(v is None or (_num(v) and -1e-12 <= v <= 1 + 1e-12) for v in bm):
            errors.append("tile_bmax entries must be null or numbers in [0, 1]")
        if not isinstance(sel, list) or not all(_int(i) for i in sel):
            errors.append("selected_tiles must be a list of integer tile indices")
        elif sel != sorted(set(sel)) or (n_tiles is not None and any(i < 0 or i >= n_tiles for i in sel)):
            errors.append("selected_tiles must be unique, ascending, zero-based tile indices")
        if status == "NO_BIMODAL_TILE":
            if sel not in ([], None) and isinstance(sel, list):
                errors.append("selected_tiles must be empty when status is NO_BIMODAL_TILE")
            for name, v in (("split_index", split), ("threshold", thr), ("criterion", crit)):
                if v is not None:
                    errors.append(f"{name} must be null when status is NO_BIMODAL_TILE")
            return errors
        if not _int(split) or split < 0:
            errors.append("split_index must be a non-negative integer when status is OK")
        if not _num(thr):
            errors.append("threshold must be a finite number when status is OK")
        if not _num(crit):
            errors.append("criterion must be a finite number when status is OK")
        if data and not errors:
            edges = data["bin_edges"]
            if split > len(edges) - 3:
                errors.append("split_index is outside the valid range 0..B-2")
            elif abs(thr - edges[split + 1]) > 1e-12:
                errors.append("threshold must equal bin_edges[split_index + 1]")
        return errors

    def compare(self, result: dict, expected: dict, tol: dict) -> list[str]:
        if result.get("status") != expected["status"]:
            return [f"expected status {expected['status']}, got {result.get('status')!r}"]
        problems = []
        if "selected_tiles" in expected and result.get("selected_tiles") != expected["selected_tiles"]:
            problems.append(f"expected selected_tiles {expected['selected_tiles']}, got {result.get('selected_tiles')!r}")
        if "tile_bmax" in expected and expected["tile_bmax"] is not None:
            got, t = result.get("tile_bmax") or [], tol.get("tile_bmax", 1e-9)
            bad = [i for i, (e, g) in enumerate(zip(expected["tile_bmax"], got))
                   if (e is None) != (g is None) or (e is not None and abs(e - g) > t)]
            if bad or len(got) != len(expected["tile_bmax"]):
                problems.append(f"tile_bmax differs from the expected values at tiles {bad[:10]}")
        if expected["status"] == "OK":
            if "split_index" in expected and result.get("split_index") != expected["split_index"]:
                problems.append(f"expected split_index {expected['split_index']}, got {result.get('split_index')!r}")
            if "threshold" in expected and not (_num(result.get("threshold")) and
                                                abs(result["threshold"] - expected["threshold"]) <= tol.get("threshold", 1e-12)):
                problems.append(f"expected threshold {expected['threshold']}, got {result.get('threshold')!r}")
            if "criterion" in expected and not (_num(result.get("criterion")) and
                                                abs(result["criterion"] - expected["criterion"]) <= tol.get("criterion", 1e-9)):
                problems.append("criterion differs from the expected value")
        return problems


# ---------------------------------------------------------------- change detection
class ChangeDetection:
    FIELDS = ("status", "n", "mean", "std", "threshold", "flood")
    STATUSES = ("OK", "NO_VALID_PIXELS", "INVALID_INPUT")

    def schema_errors(self, result: Any, data: dict | None) -> list[str]:
        errors = _field_errors(result, self.FIELDS)
        if errors and not isinstance(result, dict):
            return errors
        status = result.get("status")
        if status not in self.STATUSES:
            return errors + [f"status must be one of {list(self.STATUSES)}, got {status!r}"]
        if status == "INVALID_INPUT":
            for name in self.FIELDS[1:]:
                if result.get(name) is not None:
                    errors.append(f"{name} must be null when status is INVALID_INPUT")
            return errors
        n_px = len(data["pre_db"]) if data else None
        flood = result.get("flood")
        if not isinstance(flood, list) or (n_px is not None and len(flood) != n_px):
            errors.append("flood must be a list with one entry per pixel")
        elif not all(v is None or (_int(v) and v in (0, 1)) for v in flood):
            errors.append("flood entries must be 0, 1 or null")
        if status == "NO_VALID_PIXELS":
            if not (_int(result.get("n")) and result["n"] == 0):
                errors.append("n must be the integer 0 when status is NO_VALID_PIXELS")
            for name in ("mean", "std", "threshold"):
                if result.get(name) is not None:
                    errors.append(f"{name} must be null when status is NO_VALID_PIXELS")
            if isinstance(flood, list) and any(v is not None for v in flood):
                errors.append("every flood entry must be null when status is NO_VALID_PIXELS")
            return errors
        if not _int(result.get("n")) or result["n"] < 1:
            errors.append("n must be a positive integer when status is OK")
        for name in ("mean", "std", "threshold"):
            if not _num(result.get(name)):
                errors.append(f"{name} must be a finite number when status is OK")
        if _num(result.get("std")) and result["std"] < 0:
            errors.append("std must be non-negative")
        return errors

    def compare(self, result: dict, expected: dict, tol: dict) -> list[str]:
        if result.get("status") != expected["status"]:
            return [f"expected status {expected['status']}, got {result.get('status')!r}"]
        problems = []
        if "n" in expected and result.get("n") != expected["n"]:
            problems.append(f"expected n {expected['n']}, got {result.get('n')!r}")
        rel = tol.get("relative", 1e-9)
        for name in ("mean", "std", "threshold"):
            if name in expected and expected[name] is not None:
                got = result.get(name)
                if not (_num(got) and abs(got - expected[name]) <= rel * max(1.0, abs(expected[name]))):
                    problems.append(f"expected {name} {expected[name]}, got {got!r}")
        if "flood" in expected:
            got = result.get("flood")
            if not isinstance(got, list) or len(got) != len(expected["flood"]):
                problems.append("flood has the wrong length")
            else:
                bad = [i for i, (e, g) in enumerate(zip(expected["flood"], got)) if e != g]
                if bad:
                    problems.append(f"flood differs from the expected codes at {len(bad)} pixels (first {bad[:5]})")
        return problems


CONTRACTS = {"bmax_otsu": BmaxOtsu(), "change_detection": ChangeDetection()}
