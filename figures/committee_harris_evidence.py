"""Native Harris raster inputs, confusion counts and map classes for Figures A/B.

Sources are relative to a local llm-codegen-eval checkout and to the registered
B48 human results folder. No network calls or model executions are required.
The integer classes retain the meanings and order of the geographic v7 plates.
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
from dataclasses import dataclass
from pathlib import Path

# The archived map renderer also used the wheel-bundled PROJ database. Some
# Windows GIS installations set a system PROJ_LIB for a different GDAL build.
for _name in ("PROJ_LIB", "PROJ_DATA"):
    os.environ.pop(_name, None)

import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer


COLORS = ("#FFFFFF", "#F1F2F3", "#0072B2", "#D55E00", "#009E73", "#ADB7C0", "#6F8293")
RGB = [int(color[i:i + 2], 16) for color in COLORS for i in (1, 3, 5)]
COUNTY_WINDOW = Path("evaluator_only/s24_windows/harvey_w0")
TRUTH_FILE = COUNTY_WINDOW / "gt/EMSR229_01HOUSTON_01DELINEATION_MONIT01_v1/labels.tif"
MASK_FILE = COUNTY_WINDOW / "inputs/run_09/input_domains.npz"
REGISTERED_DOMAIN_SIZE = 11_036_553
REGISTERED_FLOOD_SIZE = 242_553
FIGURE_13_CLASS_HASHES = {
    "ems": "b27de8d513b8a7418b783a624c56c757cc6fd52616e2e7aa7ff7531e57ae310d",
    "cd": "4cde59bee29a7f039b8c2360bd3de5213cb296c7641b59ad3772dd1c9175658e",
    "ge1": "d9c7f5d71361b397e070124d93da4784b26f93bd8ea5f77c77339f1f301be49c",
}


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    pathname: Path
    expected_f1: str
    human: bool = False


def sources() -> list[Source]:
    base = Path("evaluator_only")
    task = "L2_harvey_w0_"
    result = Path("reference_outputs/flood.tif")
    items = [
        Source("ki", "Specified KI", base / (task + "ki") / "reference_versions/asset_20261027" / result, "0.029"),
        Source("bo", "Specified BO", base / (task + "bo") / result, "0.000"),
        Source("cd", "Specified CD", base / (task + "cd") / result, "0.145"),
    ]
    runs = [
        ("ge1", "GE", "react", 1, 1, "0.279"), ("ge2", "GE", "react", 2, 1, "0.442"),
        ("ge4", "GE", "react", 4, 2, "0.412"), ("ge5", "GE", "react", 5, 2, "0.329"),
        ("oa1", "OA", "react", 1, 2, "0.359"), ("oa2", "OA", "react", 2, 2, "0.409"),
        ("oa4", "OA", "react", 4, 1, "0.414"), ("fixed1", "OA", "fixed", 1, 2, "0.320"),
        ("fixed4", "OA", "fixed", 4, 2, "0.279"), ("fixed5", "OA", "fixed", 5, 2, "0.301"),
    ]
    for key, model, workflow, run, version, score in runs:
        short_name = {"GE": "Gemini", "OA": "GPT"}[model]
        condition = {"react": "ReAct", "fixed": "Fixed"}[workflow]
        title = f"{short_name} {condition} r{run}"
        path = (Path("runs/main_C_open_w0/trajectories") / f"C__C-{model}__{workflow}__r{run}"
                / f"v{version}/work/outputs/flood.tif")
        items.append(Source(key, title, path, score))
    for method, band, score in (("KI", "flood_clean", "0.323"), ("BO", "flood_clean", "0.188"),
                                ("CD", "cd_confirmed_clean", "0.301")):
        path = Path(f"Harris_W0_S1Only_{method}_{band}_20170818_20170830.tif")
        items.append(Source("human_" + method.lower(), "Human " + method, path, score, True))
    return items


@dataclass(frozen=True)
class MapImage:
    full: str
    inset: str


def encoded_png(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", bits=4, compress_level=7)
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def native_images(classes: np.ndarray) -> MapImage:
    height, width = classes.shape
    image = Image.frombytes("P", (width, height), classes.tobytes())
    image.putpalette(RGB)
    # Fig. 13 v7: x = west + [30, 38] km, y = south + [8, 16] km.
    inset = image.crop((3000, height - 1600, 3800, height - 800))
    return MapImage(encoded_png(image), encoded_png(inset))


def labels_present(array: np.ndarray, description: str) -> list[int]:
    if array.dtype != np.uint8:
        raise ValueError(f"{description}: expected byte labels; found {array.dtype}")
    present = np.flatnonzero(np.bincount(array.ravel(), minlength=256)).tolist()
    if set(present) - {0, 1, 2, 255}:
        raise ValueError(f"{description}: unexpected label values {present}")
    return present


@dataclass
class Evidence:
    maps: dict[str, MapImage]
    report: dict
    extent: tuple[float, float, float, float]


def agreement(truth, prediction, eligible, base_classes):
    out = base_classes.copy()
    counts = {}
    for code, true_value, predicted_value, name in (
        (1, 0, 0, "TN"), (2, 1, 1, "TP"), (3, 0, 1, "FP"), (4, 1, 0, "FN")
    ):
        in_class = eligible & (truth == true_value) & (prediction == predicted_value)
        counts[name] = int(np.count_nonzero(in_class))
        out[in_class] = code
    unknown = eligible & (prediction != 0) & (prediction != 1)
    counts["U1"] = int(np.count_nonzero(unknown & (truth == 1)))
    counts["U0"] = int(np.count_nonzero(unknown & (truth == 0)))
    total = 2 * counts["TP"] + counts["FP"] + counts["FN"] + counts["U1"]
    if not total or sum(counts.values()) != REGISTERED_DOMAIN_SIZE:
        raise ValueError("Counts failed the domain or denominator check")
    return out, counts, 2 * counts["TP"] / total


def correctness_difference(truth, agent, cd, eligible, base_classes):
    # A correctness comparison requires an actual binary answer from both maps.
    # Non-binary predictions retain code 5 (unknown) even where both abstained.
    # The separately reported F1 uses all eligible pixels and charges every U1.
    joint = eligible & (agent <= 1) & (cd <= 1)
    a_right, cd_right = (agent == truth), (cd == truth)
    out = base_classes.copy()
    out[joint] = 1
    out[joint & a_right & ~cd_right] = 2
    out[joint & ~a_right & cd_right] = 3
    counts = {
        "only_agent_correct": int(np.count_nonzero(joint & a_right & ~cd_right)),
        "only_cd_correct": int(np.count_nonzero(joint & ~a_right & cd_right)),
        "both_correct": int(np.count_nonzero(joint & a_right & cd_right)),
        "both_wrong": int(np.count_nonzero(joint & ~a_right & ~cd_right)),
        "unclassified_by_either": int(np.count_nonzero(eligible & ~joint)),
    }
    if sum(counts.values()) != REGISTERED_DOMAIN_SIZE:
        raise ValueError("The correctness-difference classes do not partition the evaluation domain")
    counts["unclassified_by_either_reference_flood"] = int(np.count_nonzero(eligible & ~joint & (truth == 1)))
    return out, counts


def load_evidence(evaluation: Path, human_results: Path, encode: bool = True) -> Evidence:
    with rasterio.open(evaluation / TRUTH_FILE) as dataset:
        truth, affine, crs = dataset.read(1), dataset.transform, dataset.crs
        b = dataset.bounds
        extent = (b.left / 1000, b.right / 1000, b.bottom / 1000, b.top / 1000)
    if crs.to_epsg() != 5070 or truth.shape != (4096, 4096) or (affine.a, affine.e) != (10, -10):
        raise ValueError("Unexpected Harris CRS, resolution or dimensions")
    if not np.allclose(extent, (49.85, 90.81, 747.46, 788.42), rtol=0, atol=1e-9):
        raise ValueError(f"Harris map frame differs from the Fig. 13 frame: {extent}")
    labels_present(truth, "EMSR229 MONIT01")
    with np.load(evaluation / MASK_FILE, allow_pickle=False) as masks:
        county, permanent = masks["county"], masks["permanent"]
    if any(m.shape != truth.shape or m.dtype != np.bool_ for m in (county, permanent)):
        raise ValueError("County or permanent mask does not match the registered grid")
    eligible = county & (truth <= 1) & ~permanent
    domain_n = int(eligible.sum())
    positive_n = int(np.count_nonzero(eligible & (truth == 1)))
    if (domain_n, positive_n) != (REGISTERED_DOMAIN_SIZE, REGISTERED_FLOOD_SIZE):
        raise ValueError(f"Unexpected reference product/domain: {domain_n=}, {positive_n=}")
    base = np.zeros(truth.shape, np.uint8)
    base[county] = 5
    base[county & permanent] = 6
    report = {
        "label_file": TRUTH_FILE.as_posix(), "domain_masks": MASK_FILE.as_posix(),
        "extent_km_epsg5070": extent, "eligible": domain_n, "reference_flood": positive_n,
        "conservative_f1": "2*TP/(2*TP+FP+FN+U1)",
        "correctness_difference_domain": "eligible and both predictions in {0,1}",
        "maps": {}, "native_class_sha256": {},
    }
    maps, pair = {}, {}

    def retain(key, classes):
        digest = hashlib.sha256(classes.data).hexdigest()
        if key in FIGURE_13_CLASS_HASHES and digest != FIGURE_13_CLASS_HASHES[key]:
            raise ValueError(f"{key}: map classes differ from the archived Fig. 13")
        report["native_class_sha256"][key] = digest
        if encode:
            maps[key] = native_images(classes)

    ems = base.copy()
    ems[eligible & (truth == 0)], ems[eligible & (truth == 1)] = 1, 2
    retain("ems", ems)
    del ems
    for source in sources():
        path = (human_results if source.human else evaluation) / source.pathname
        with rasterio.open(path) as dataset:
            if dataset.transform != affine or dataset.crs != crs or dataset.shape != truth.shape:
                raise ValueError(f"{source.title}: grid or CRS differs from EMSR229 MONIT01")
            pred = dataset.read(1)
        codes = labels_present(pred, source.title)
        if source.human and codes != [0, 1, 255]:
            raise ValueError(f"{source.title}: B48 human map encoding does not match the registry")
        out, counts, f1 = agreement(truth, pred, eligible, base)
        if f"{f1:.3f}" != source.expected_f1:
            raise ValueError(f"{source.title}: recomputed {f1:.9f}, expected {source.expected_f1}")
        classified = sum(counts[k] for k in ("TP", "FP", "FN", "TN"))
        if source.key == "bo" and classified != 0:
            raise ValueError("Specified BO has classified pixels in the fixed domain")
        report["maps"][source.key] = {
            "title": source.title, "input": source.pathname.as_posix(), "values": codes,
            "input_root": "human-results" if source.human else "evaluation-root",
            "counts": counts, "classified": classified, "f1": f1,
        }
        retain(source.key, out)
        if source.key in ("ge2", "cd"):
            pair[source.key] = pred
    change, counts = correctness_difference(truth, pair["ge2"], pair["cd"], eligible, base)
    retain("difference", change)
    report["correctness_difference_counts"] = counts
    return Evidence(maps, report, extent)


class GeographicFrame:
    """Coordinate geometry from v7 draw_revised_maps.geographic_axes and panel."""

    def __init__(self, extent):
        self.west, self.east, self.south, self.north = extent
        inv = Transformer.from_crs(5070, 4326, always_xy=True)
        fwd = Transformer.from_crs(4326, 5070, always_xy=True)

        def ticks(low, high, geo_fn, step):
            levels = np.arange(np.ceil(geo_fn(low) / step) * step, geo_fn(high) + 1e-10, step)
            output = []
            for level in levels:
                a, b = low, high
                for _ in range(50):
                    mid = (a + b) / 2
                    if geo_fn(mid) < level:
                        a = mid
                    else:
                        b = mid
                pos = (a + b) / 2
                if min(pos - low, high - pos) >= .035 * (high - low):
                    if abs(geo_fn(pos) - level) > 1e-9:
                        raise ValueError("Geographic tick did not intersect the frame")
                    output.append((float(level), float(pos)))
            return output

        self.lon = ticks(self.west, self.east, lambda x: inv.transform(x * 1000, self.south * 1000)[0], .2)
        self.lat = ticks(self.south, self.north, lambda y: inv.transform(self.west * 1000, y * 1000)[1], .1)
        corners_x = np.array([self.west, self.west, self.east, self.east]) * 1000
        corners_y = np.array([self.south, self.north, self.south, self.north]) * 1000
        lons, lats = inv.transform(corners_x, corners_y)
        self.graticules = []
        for line_lon, _ in self.lon:
            lat_range = np.linspace(lats.min() - .1, lats.max() + .1, 180)
            self.graticules.append(fwd.transform(np.full_like(lat_range, line_lon), lat_range))
        for line_lat, _ in self.lat:
            lon_range = np.linspace(lons.min() - .1, lons.max() + .1, 180)
            self.graticules.append(fwd.transform(lon_range, np.full_like(lon_range, line_lat)))
        cx, cy = (self.west + self.east) * 500, (self.south + self.north) * 500
        center_lon, center_lat = inv.transform(cx, cy)
        nx, ny = fwd.transform(center_lon, center_lat + .05)
        norm = np.hypot(nx - cx, ny - cy)
        self.north_vector = ((nx - cx) / norm * .095, (ny - cy) / norm * .095)
