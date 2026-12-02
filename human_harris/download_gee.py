"""按固定 10 m 网格下载 GEE 像元和 GeoTIFF；支持断点续传。"""

import concurrent.futures
import hashlib
import json
import os
import time
from pathlib import Path

import ee
import numpy as np
import rasterio
from rasterio._env import set_proj_data_search_path
from rasterio.transform import Affine
from rasterio.windows import Window

from config import CRS, HEIGHT, PROJECT, TRANSFORM, WIDTH, pixel_grid


_bundled_proj = Path(rasterio.__file__).parent / "proj_data"
if (_bundled_proj / "proj.db").exists():
    os.environ["PROJ_DATA"] = str(_bundled_proj)
    os.environ["PROJ_LIB"] = str(_bundled_proj)
    set_proj_data_search_path(str(_bundled_proj))
_bundled_gdal = Path(rasterio.__file__).parent / "gdal_data"
if _bundled_gdal.is_dir():
    os.environ["GDAL_DATA"] = str(_bundled_gdal)


def initialize_worker():
    ee.Initialize(project=PROJECT)
    ee.data.setDeadline(300000)


def validate_tile(path, kind, row, col, height, width, bands):
    if kind == "inputs":
        data = np.load(path, mmap_mode="r")
        if data.shape != (height, width) or list(data.dtype.names or ()) != bands:
            raise ValueError(f"Invalid input tile: {path.name}")
        if data.dtype["pre"].itemsize != 8 or data.dtype["post"].itemsize != 8:
            raise ValueError("Filtered inputs must retain float64 precision")
    else:
        with rasterio.open(path) as data:
            expected = Affine(*TRANSFORM) * Affine.translation(col, row)
            if (data.shape != (height, width) or data.count != len(bands)
                    or data.crs.to_string() != CRS or data.transform != expected
                    or set(data.dtypes) != {"uint8"}):
                raise ValueError(f"Invalid output tile: {path.name}")
            if data.descriptions != tuple(bands):
                raise ValueError(f"Band order mismatch: {data.descriptions}")
            if not np.isin(data.read(), [0, 1, 2, 255]).all():
                raise ValueError("Unexpected classification value")


def complete_geotiff_metadata(path, bands):
    with rasterio.open(path, "r+") as source:
        if source.crs is None or source.crs.to_wkt().startswith("LOCAL_CS["):
            source.crs = CRS
        elif source.crs.to_string() != CRS:
            raise ValueError("Returned GeoTIFF has a conflicting CRS")
        if source.descriptions == (None,) * len(bands):
            for index, name in enumerate(bands, 1):
                source.set_band_description(index, name)
        source.update_tags(grid_metadata_source="Explicit Earth Engine computePixels request")


def fetch_tile(job):
    graph, kind, filename, row, col, height, width, bands = job
    path = Path(filename)
    if path.exists():
        validate_tile(path, kind, row, col, height, width, bands)
        return {"file": path.name, "cached": True, "seconds": 0}
    temporary = path.with_suffix(path.suffix + ".partial")
    if temporary.exists():
        try:
            if kind != "inputs":
                complete_geotiff_metadata(temporary, bands)
            validate_tile(temporary, kind, row, col, height, width, bands)
            os.replace(temporary, path)
            return {"file": path.name, "cached": True, "seconds": 0}
        except Exception:
            pass
    started = time.monotonic()
    for attempt in range(3):
        try:
            result = ee.data.computePixels({
                "expression": ee.deserializer.fromJSON(graph),
                "fileFormat": "NUMPY_NDARRAY" if kind == "inputs" else "GEO_TIFF",
                "grid": pixel_grid(row, col, height, width), "bandIds": bands,
            })
            if kind == "inputs":
                with temporary.open("wb") as handle:
                    np.save(handle, result, allow_pickle=False)
            else:
                temporary.write_bytes(result)
                complete_geotiff_metadata(temporary, bands)
            validate_tile(temporary, kind, row, col, height, width, bands)
            os.replace(temporary, path)
            return {"file": path.name, "cached": False, "seconds": round(time.monotonic() - started, 2)}
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def download_stack(image, bands, folder, kind, workers=3, tile_size=1024):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    graph = image.serialize()
    identity = {"graph_sha256": hashlib.sha256(graph.encode()).hexdigest(),
                "kind": kind, "bands": list(bands), "crs": CRS, "transform": TRANSFORM,
                "height": HEIGHT, "width": WIDTH, "tile_size": tile_size}
    manifest = folder / "manifest.json"
    if not manifest.exists() and any(folder.iterdir()):
        raise ValueError(f"Existing cache has no calculation manifest: {folder}")
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")) != identity:
        raise ValueError(f"Cache belongs to a different calculation: {folder}")
    manifest.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    jobs, tiles = [], []
    for row in range(0, HEIGHT, tile_size):
        for col in range(0, WIDTH, tile_size):
            height, width = min(tile_size, HEIGHT - row), min(tile_size, WIDTH - col)
            path = folder / (f"r{row:04d}_c{col:04d}" + (".npy" if kind == "inputs" else ".tif"))
            tiles.append((path, row, col, height, width))
            jobs.append((graph, kind, str(path), row, col, height, width, list(bands)))
    log = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker) as pool:
        futures = [pool.submit(fetch_tile, job) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            log.append(result)
            print(f"{kind} {len(log)}/{len(jobs)} {result['file']} {result['seconds']} s", flush=True)
            (folder / "download_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    return tiles


def load_inputs(tiles):
    arrays = {}
    for path, row, col, height, width in tiles:
        tile = np.load(path, mmap_mode="r")
        if not arrays:
            arrays = {name: np.empty((HEIGHT, WIDTH), dtype=tile.dtype[name]) for name in tile.dtype.names}
        for name in arrays:
            arrays[name][row:row + height, col:col + width] = tile[name]
    for role in ("pre", "post"):
        arrays[role][arrays[role] == -9999] = np.nan
    return arrays


def assemble_outputs(tiles, names, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    profile = {"driver": "GTiff", "width": WIDTH, "height": HEIGHT, "count": 1,
               "dtype": "uint8", "crs": CRS, "transform": Affine(*TRANSFORM),
               "nodata": 255, "tiled": True, "blockxsize": 256, "blockysize": 256,
               "compress": "deflate", "predictor": 2}
    paths = {}
    for index, name in enumerate(names, 1):
        path = destination / f"Harris_W0_S1Only_{name}_20170818_20170830.tif"
        with rasterio.open(path, "w", **profile) as target:
            target.set_band_description(1, name)
            target.update_tags(pre_date="2017-08-18", post_date="2017-08-30", source="Google Earth Engine",
                               method=name.split("_")[0], mode="OPTIMIZED",
                               classes="0=non_target;1=target;2=unknown;255=outside_county_nodata")
            for tile_path, row, col, height, width in tiles:
                with rasterio.open(tile_path) as source:
                    target.write(source.read(index), 1, window=Window(col, row, width, height))
        paths[name] = path
    return paths
