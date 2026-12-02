"""Grid check and pixel comparison of GeoTIFF outputs (requires rasterio).

Used for L3: a generated raster is compared with (a) the reference
implementation's raster and (b) independent labels (CEMS), after verifying that
CRS, transform, size, band count and dtype match the frozen grid.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from floodeval.metrics import compare, unknown_agreement


def _open(path: str | Path):
    try:
        import rasterio  # imported lazily: not needed for L1
    except ImportError as error:  # pragma: no cover - environment dependent
        raise RuntimeError("rasterio is required for raster grading") from error
    return rasterio.open(path)


def grid_problems(candidate: str | Path, frozen: str | Path) -> list[str]:
    problems = []
    with _open(candidate) as a, _open(frozen) as b:
        if a.crs != b.crs:
            problems.append(f"CRS {a.crs} != frozen {b.crs}")
        if (a.width, a.height) != (b.width, b.height):
            problems.append(f"size {a.width}x{a.height} != frozen {b.width}x{b.height}")
        if not np.allclose(tuple(a.transform)[:6], tuple(b.transform)[:6], rtol=0, atol=1e-6):
            problems.append(f"transform {tuple(a.transform)[:6]} != frozen {tuple(b.transform)[:6]}")
        if a.count != 1:
            problems.append(f"expected 1 band, found {a.count}")
        if a.dtypes[0] != "uint8":
            problems.append(f"dtype {a.dtypes[0]} != uint8")
        if a.nodata != 255:
            problems.append(f"NoData {a.nodata} != 255")
    return problems


def read_band(path: str | Path) -> np.ndarray:
    with _open(path) as dataset:
        return dataset.read(1)


def grade_raster(candidate: str | Path, reference: str | Path, labels: str | Path | None = None,
                 domain: str | Path | None = None) -> dict[str, Any]:
    problems = grid_problems(candidate, reference)
    if problems:
        return {"grid_ok": False, "grid_problems": problems}
    pred, ref = read_band(candidate), read_band(reference)
    bad = sorted(set(np.unique(pred).tolist()) - {0, 1, 2, 255})
    if bad:
        return {"grid_ok": True, "values_ok": False, "invalid_values": bad[:20]}
    mask = read_band(domain).astype(bool) if domain else None
    out: dict[str, Any] = {
        "grid_ok": True,
        "values_ok": True,
        "vs_reference": compare(pred, ref, mask),
        "unknown_agreement_vs_reference": unknown_agreement(pred, ref),
    }
    if labels:
        label_problems = grid_problems(labels, reference)
        out["vs_labels"] = (
            {"grid_problems": label_problems} if label_problems else compare(pred, read_band(labels), mask)
        )
    return out
