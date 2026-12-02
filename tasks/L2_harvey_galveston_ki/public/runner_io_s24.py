"""Runner-supplied helper for main-study L2 tasks. Do not modify.

get_inputs()              initialise Earth Engine in this process and return public inputs
save_raster(image, name)  export one binary image on the frozen window grid

The helper performs no thresholding, water/flood logic, permanent-water
interpretation or reference lookup. Encoding written to disk (uint8):
0 = classified 0, 1 = classified 1, 2 = unknown inside the county,
255 = outside the county (GeoTIFF NoData).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ALLOWED_NAMES = ("pre_water", "post_water", "flood")


def _use_rasterio_bundled_proj() -> None:
    """Use rasterio's bundled PROJ database (avoids conflicts with other PROJ installs)."""
    import importlib.util

    spec = importlib.util.find_spec("rasterio")
    if spec is not None and spec.origin is not None:
        bundled = Path(spec.origin).resolve().parent / "proj_data"
        if (bundled / "proj.db").exists():
            os.environ["PROJ_LIB"] = str(bundled)
            os.environ["PROJ_DATA"] = str(bundled)


_use_rasterio_bundled_proj()
OUTPUT_DIR = Path("outputs")
_STATE: dict = {}


def _task() -> dict:
    if "task" not in _STATE:
        _STATE["task"] = json.loads(Path("task.json").read_text(encoding="utf-8"))
    return _STATE["task"]


def _deadline() -> float | None:
    value = os.environ.get("FLOODEVAL_DEADLINE")
    return float(value) if value else None


def validate_county_metadata(metadata: dict, task: dict) -> None:
    """Verify the registered immutable asset grid before using any pixels."""
    expected = task['county_asset_grid']
    bands = metadata.get('bands', [])
    if metadata.get('type') != 'IMAGE' or len(bands) != 1:
        raise ValueError('county asset type or band count mismatch')
    band = bands[0]
    grid = band.get('grid', {})
    affine = grid.get('affineTransform', {})
    transform = [affine.get(k, 0) for k in ('scaleX','shearX','translateX','shearY','scaleY','translateY')]
    if band.get('id') != task['county_asset_band'] or band.get('id') != 'b1':
        raise ValueError('county asset band mismatch')
    if grid.get('dimensions') != {'width': expected['width'], 'height': expected['height']}:
        raise ValueError('county asset dimensions mismatch')
    if grid.get('crsCode') != expected['crs'] or transform != expected['transform']:
        raise ValueError('county asset projection/transform mismatch')
    if band.get('pyramidingPolicy') != 'SAMPLE':
        raise ValueError('county asset pyramiding policy mismatch')
    if metadata.get('updateTime') is not None and metadata['updateTime'] != task['county_asset_update_time']:
        raise ValueError('county asset update time mismatch')


def get_inputs() -> dict:
    """Return the registered asset county and unchanged raw JRC 2016 inputs."""
    task = _task()
    import ee
    if 'ee' not in _STATE:
        ee.Initialize(project=task['gee_project'])
        _STATE['ee'] = ee
    if 'inputs' not in _STATE:
        validate_county_metadata(ee.data.getAsset(task['county_asset_id']), task)
        raw = ee.Image(task['county_asset_id']).select(task['county_asset_band'])
        county = raw.updateMask(raw.eq(1)).rename('county')
        jrc = (ee.ImageCollection('JRC/GSW1_4/YearlyHistory').filter(ee.Filter.eq('year', 2016))
               .first().select('waterClass'))
        obs = ee.Image('JRC/GSW1_4/Metadata').select('valid_obs')
        _STATE['inputs'] = {'county_mask': county, 'jrc_waterclass': jrc, 'jrc_valid_obs': obs}
    return dict(_STATE['inputs'])


def _download(image, task: dict) -> bytes:
    url = image.getDownloadURL({
        "crs": task["crs"], "crs_transform": task["window_transform"],
        "dimensions": f"{task['width']}x{task['height']}", "format": "GEO_TIFF",
    })
    deadline = _deadline()
    timeout = 600.0 if deadline is None else deadline - time.time()
    if timeout <= 0:
        raise TimeoutError("shared export deadline reached before download")
    with urllib.request.urlopen(url, timeout=timeout) as response:
        return response.read()


def save_raster(image, name: str) -> dict:
    """Export one single-band image whose unmasked values are only 0 or 1. Returns a receipt."""
    import numpy as np
    import rasterio
    from rasterio.transform import Affine

    ee = _STATE.get("ee")
    if ee is None:
        raise RuntimeError("call get_inputs() before save_raster()")
    task = _task()
    allowed = tuple(task.get("allowed_outputs", ALLOWED_NAMES))
    if name not in allowed:
        raise ValueError(f"name must be one of {allowed}")
    final = OUTPUT_DIR / f"{name}.tif"
    if final.exists() or name in _STATE.setdefault("saved", set()):
        raise ValueError(f"{name} was already saved")
    deadline = _deadline()
    if deadline is not None and time.time() >= deadline:
        raise TimeoutError("shared export deadline reached")
    image = ee.Image(image)
    n_bands = image.bandNames().size().getInfo()
    if n_bands != 1:
        raise ValueError(f"expected a one-band image, got {n_bands} bands")
    county = get_inputs()["county_mask"]
    valid = image.mask().gt(0)
    value = image.unmask(0)
    encoded = (ee.Image(2)
               .where(valid.And(value.eq(0)), 0)
               .where(valid.And(value.eq(1)), 1)
               .where(valid.And(value.neq(0)).And(value.neq(1)), 254)
               .where(county.unmask(0).eq(0), 255)
               .toUint8())
    payload = _download(encoded, task)
    with rasterio.MemoryFile(io.BytesIO(payload)) as mem, mem.open() as src:
        if (src.width, src.height) != (task["width"], task["height"]):
            raise ValueError("downloaded size differs from the frozen grid")
        if not np.allclose(tuple(src.transform)[:6], task["window_transform"], atol=1e-6):
            raise ValueError("downloaded transform differs from the frozen grid")
        data = src.read(1)
    if (data == 254).any():
        raise ValueError(f"{name}: unmasked values other than 0 or 1 were supplied")
    OUTPUT_DIR.mkdir(exist_ok=True)
    temporary = OUTPUT_DIR / f".{name}.tif.part"
    profile = {"driver": "GTiff", "width": task["width"], "height": task["height"], "count": 1,
               "dtype": "uint8", "crs": task["crs"], "transform": Affine(*task["window_transform"]),
               "nodata": 255, "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512}
    with rasterio.open(temporary, "w", **profile) as dst:
        dst.write(data, 1)
    with rasterio.open(temporary) as check:  # reopen and verify before publishing
        reread = check.read(1)
        if not np.array_equal(reread, data) or check.nodata != 255:
            raise ValueError("verification of the written file failed")
    temporary.replace(final)
    _STATE["saved"].add(name)
    values, counts = np.unique(data, return_counts=True)
    receipt = {
        "name": name, "path": str(final), "status": "completed",
        "sha256": hashlib.sha256(final.read_bytes()).hexdigest(),
        "width": task["width"], "height": task["height"], "crs": task["crs"],
        "transform": task["window_transform"], "value_counts": {str(int(v)): int(c) for v, c in zip(values, counts)},
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    log = OUTPUT_DIR / "receipts.jsonl"
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(receipt) + "\n")
    return receipt
