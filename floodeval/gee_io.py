"""Grid-exact Earth Engine downloads (shared by the evaluator and runner_io).

Images are requested with crs + crs_transform + dimensions (no scale, no region),
so every pixel lands on the frozen grid. Large grids are split into tiles that
stay below the documented 32 MB / 10,000-pixel request limits.
"""

from __future__ import annotations

import io
import math
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

GEE_PROJECT = "YOUR_EE_PROJECT"
EPSG = "EPSG:5070"


def init_ee(project: str = GEE_PROJECT):
    import ee

    ee.Initialize(project=project)
    return ee


def _fetch(url: str, timeout: float, retries: int = 1) -> bytes:
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
            time.sleep(5)
    raise AssertionError("unreachable")


def download_array(image, transform, width: int, height: int, *, deadline: float | None = None,
                   tile: int = 2048, dtype=np.uint8) -> np.ndarray:
    """Download a single-band image on the grid (transform = EE affine [a,b,c,d,e,f])."""
    import rasterio

    a, b, c, d, e, f = transform
    out = np.zeros((height, width), dtype=dtype)
    for row in range(0, height, tile):
        for col in range(0, width, tile):
            h, w = min(tile, height - row), min(tile, width - col)
            sub = [a, b, c + a * col, d, e, f + e * row]
            url = image.getDownloadURL({"crs": EPSG, "crs_transform": sub,
                                        "dimensions": f"{w}x{h}", "format": "GEO_TIFF"})
            remaining = None if deadline is None else deadline - time.time()
            if remaining is not None and remaining <= 0:
                raise TimeoutError("shared export deadline reached")
            payload = _fetch(url, timeout=min(600.0, remaining) if remaining else 600.0)
            with rasterio.MemoryFile(io.BytesIO(payload)) as mem, mem.open() as src:
                if (src.width, src.height) != (w, h):
                    raise ValueError(f"tile size {src.width}x{src.height} != requested {w}x{h}")
                got = tuple(src.transform)[:6]
                if not np.allclose(got, sub, atol=1e-6):
                    raise ValueError(f"tile transform {got} != requested {sub}")
                out[row:row + h, col:col + w] = src.read(1)
    return out


def write_geotiff(path: Path, array: np.ndarray, transform, *, nodata=None) -> None:
    import rasterio
    from rasterio.transform import Affine

    a, b, c, d, e, f = transform
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    profile = {"driver": "GTiff", "width": array.shape[1], "height": array.shape[0], "count": 1,
               "dtype": array.dtype.name, "crs": EPSG, "transform": Affine(a, b, c, d, e, f),
               "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512}
    if nodata is not None:
        profile["nodata"] = nodata
    with rasterio.open(temporary, "w", **profile) as dst:
        dst.write(array, 1)
    temporary.replace(path)


def window_transform(c0: int, r0: int, parent=(10, 0, 3770, 0, -10, 788420)):
    a, b, c, d, e, f = parent
    return [a, b, c + a * c0, d, e, f + e * r0]


def tiles_needed(width: int, height: int, tile: int) -> int:
    return math.ceil(width / tile) * math.ceil(height / tile)
