"""Score locally supplied flood maps on the registered Harris County thesis domain.

python scripts/score_map.py --labels labels.tif --domains input_domains.npz \
    --prediction CD cd/flood.tif --prediction Gemini_ReAct_r2 agent/flood.tif
"""

import argparse
import csv
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from floodeval.gt_metrics import evaluate


SHAPE = (4096, 4096)
GRID = (10, 0, 49850, 0, -10, 788420)
# An NPZ has no affine or CRS. These fingerprints identify the effective primary
# domain and known positives in raster row order, independently of file compression.
PRIMARY_SHA256 = "c521c7441939c28a9a447dfbd90838ecc32ce9bf234d7168be6f1c3bafec00db"
FLOOD_SHA256 = "1b19976813540f7f6ea85f0f823f7eafc2596b1ba6cf7068955fefe6e00d8661"


def use_rasterio_data():
    # A foreign system GDAL/PROJ installation can mask the projection databases of
    # a rasterio wheel. Use the wheel's matching databases when they are bundled.
    spec = importlib.util.find_spec("rasterio")
    if not spec or not spec.origin:
        raise ImportError("The optional raster-score command requires rasterio.")
    package = Path(spec.origin).parent
    proj = package / "proj_data"
    if (proj / "proj.db").is_file():
        os.environ["PROJ_DATA"] = str(proj)
        os.environ["PROJ_LIB"] = str(proj)
    gdal = package / "gdal_data"
    if (gdal / "gdalvrt.xsd").is_file():
        os.environ["GDAL_DATA"] = str(gdal)


def read_labels(path):
    import rasterio

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Supply a local GeoTIFF: {path}")
    with rasterio.open(path) as image:
        if (image.count != 1 or image.crs is None or image.crs.to_epsg() != 5070
                or image.shape != SHAPE or tuple(image.transform)[:6] != GRID):
            raise ValueError(f"{path}: expected the registered EPSG:5070 Harris 10 m grid.")
        values = image.read(1)  # keep both explicit unknown codes, including 255
    if not np.issubdtype(values.dtype, np.integer) or not np.isin(values, [0, 1, 2, 255]).all():
        raise ValueError(f"{path}: flood and truth labels must be integers in 0, 1, 2, 255.")
    return values


def primary_county(domains):
    masks = {}
    with np.load(domains, allow_pickle=False) as archive:
        for name in ("county", "permanent"):
            mask = archive[name]
            if mask.shape != SHAPE or not np.isin(mask, [0, 1]).all():
                raise ValueError(f"{domains}: {name} must be a binary Harris-grid mask.")
            masks[name] = mask.astype(bool, copy=False)
    return masks["county"] & ~masks["permanent"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", required=True, type=Path, help="EMSR229 Houston MONIT01 reference GeoTIFF")
    parser.add_argument("--domains", required=True, type=Path, help="registered Harris input_domains.npz")
    parser.add_argument("--prediction", required=True, nargs=2, action="append", metavar=("NAME", "TIF"),
                        help="a map label and GeoTIFF, repeatable")
    args = parser.parse_args()
    if len({name for name, _ in args.prediction}) != len(args.prediction):
        parser.error("Give each prediction a distinct map label.")
    use_rasterio_data()
    truth = read_labels(args.labels)
    county = primary_county(args.domains)
    domain = county & np.isin(truth, [0, 1])
    for mask, expected in ((domain, PRIMARY_SHA256), (domain & (truth == 1), FLOOD_SHA256)):
        if hashlib.sha256(np.packbits(mask).tobytes()).hexdigest() != expected:
            raise ValueError("Reference and masks do not reproduce the registered Harris domain and flood pixels.")
    rows = []
    for name, file in args.prediction:
        result = evaluate(read_labels(file), truth, county)
        rows.append({"map": name, **result["counts"], "f1_conservative": result["metrics"]["f1_conservative"]})
    writer = csv.DictWriter(sys.stdout, fieldnames=["map", "D", "K", "TP", "FP", "FN", "TN",
                                                      "U1", "U0", "f1_conservative"], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
