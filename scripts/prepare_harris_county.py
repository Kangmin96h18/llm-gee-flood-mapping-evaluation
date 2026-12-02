"""Prepare the two local county inputs used by human_harris/run_harris.py.

Supply a lawfully obtained binary Harris county GeoTIFF on the registered grid
or a W0 NPZ with a 'county' array. A larger aligned parent GeoTIFF is cropped
without resampling. The archived W0 pixel digest is verified before writing.
The optional GeoTIFF is suitable for upload as an Earth Engine image asset.
"""

import argparse
import hashlib
import json
import os
import tempfile
from importlib.util import find_spec
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SIZE = 4096
TRANSFORM = (10, 0, 49850, 0, -10, 788420)
BOUNDS = (49850, 747460, 90810, 788420)
EXPECTED_SHA256 = "882864bcc054f92525f5e434e282bb8ef47dda2eb6fa35efc4960e946d0b1597"
EXPECTED_COUNTY_PIXELS = 13_129_423


def geotiff_library():
    # Binary Rasterio wheels may coexist with another application's PROJ.
    # Use the matching projection database shipped by the wheel when available.
    spec = find_spec("rasterio")
    if spec and spec.origin:
        bundled = Path(spec.origin).parent / "proj_data"
        if (bundled / "proj.db").is_file():
            os.environ["PROJ_DATA"] = str(bundled)
            os.environ["PROJ_LIB"] = str(bundled)
    import rasterio
    return rasterio


def county_array(path):
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            array = data["county"]
    else:
        rasterio = geotiff_library()
        from rasterio.windows import Window, from_bounds

        with rasterio.open(path) as src:
            t = src.transform
            if src.count != 1 or src.crs is None or src.crs.to_epsg() != 5070:
                raise ValueError("Expected a one-band EPSG:5070 county raster.")
            if (t.a, t.b, t.d, t.e) != (10, 0, 0, -10):
                raise ValueError("Expected a north-up 10 m county raster.")
            win = from_bounds(*BOUNDS, transform=t)
            c, r = round(win.col_off), round(win.row_off)
            if (abs(win.col_off - c) > 1e-8 or abs(win.row_off - r) > 1e-8 or c < 0 or r < 0
                    or c + SIZE > src.width or r + SIZE > src.height):
                raise ValueError("The raster does not contain the full W0 window on the registered grid.")
            array = src.read(1, window=Window(c, r, SIZE, SIZE), masked=True).filled(0)
    if array.shape != (SIZE, SIZE) or not np.isin(array, (0, 1)).all():
        raise ValueError("Expected a 4096 × 4096 binary county mask, where 1 is inside.")
    array = np.ascontiguousarray(array, dtype=np.uint8)
    if int(array.sum()) != EXPECTED_COUNTY_PIXELS or hashlib.sha256(array.data).hexdigest() != EXPECTED_SHA256:
        raise ValueError("The county pixels differ from the original W0 mask. No files were written.")
    return array


def write_geotiff(path, array):
    rasterio = geotiff_library()
    from affine import Affine

    with rasterio.open(path, "w", driver="GTiff", width=SIZE, height=SIZE, count=1, dtype="uint8",
                       crs="EPSG:5070", transform=Affine(*TRANSFORM), compress="deflate", tiled=True) as out:
        out.write(array, 1)
        out.set_band_description(1, "b1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask", type=Path)
    parser.add_argument("--asset", required=True, help="your county Earth Engine image asset ID; band b1")
    parser.add_argument("--validation-dir", type=Path, default=ROOT / "human_harris/validation")
    parser.add_argument("--geotiff", type=Path, help="optional new 10 m W0 GeoTIFF for asset ingestion")
    args = parser.parse_args()
    if not args.asset.startswith("projects/") or "/assets/" not in args.asset:
        parser.error("--asset must name a projects/PROJECT/assets/IMAGE path")
    target = args.validation_dir
    array_path = target / "verified_w0_county.npz"
    provenance_path = target / "county_source_check.json"
    if any(p.exists() for p in (array_path, provenance_path, args.geotiff) if p is not None):
        parser.error("Choose new output files or a fresh --validation-dir.")
    try:
        array = county_array(args.mask)
        provenance = {
            "status": "PASS", "scope": "local W0 mask against the registered binary pixel digest",
            "effective_county_asset_id": args.asset, "county_asset_band": "b1",
            "cloud_check": "run_harris.py compares downloaded county pixels with the verified local array",
            "crs": "EPSG:5070", "grid": list(TRANSFORM), "width": SIZE, "height": SIZE,
            "county_pixels": EXPECTED_COUNTY_PIXELS, "compared_pixels": SIZE * SIZE,
            "row_major_uint8_sha256": EXPECTED_SHA256,
        }
        target.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target) as temp:
            stage = Path(temp)
            np.savez_compressed(stage / array_path.name, county=array)
            (stage / provenance_path.name).write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
            if args.geotiff:
                args.geotiff.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(dir=args.geotiff.parent) as tif_temp:
                    tif = Path(tif_temp) / "county.tif"
                    write_geotiff(tif, array)
                    tif.replace(args.geotiff)
            for p in (array_path, provenance_path):
                (stage / p.name).replace(p)
        print(f"Verified {EXPECTED_COUNTY_PIXELS:,} county pixels. SHA-256 {EXPECTED_SHA256}")
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
