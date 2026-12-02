import json
import math
from pathlib import Path


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _is_finite_number(value):
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        try:
            converted = float(value)
        except OverflowError:
            return False
        return math.isfinite(converted)
    if isinstance(value, float):
        return math.isfinite(value)
    return False


def _to_float(value):
    if not _is_finite_number(value):
        raise ValueError("not a finite number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError("not a finite float")
    return converted


def _to_int(value):
    if isinstance(value, bool):
        raise ValueError("boolean is not an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    raise ValueError("not an integer")


def parse_input(data):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")

    if "bin_edges" not in data or "tiles" not in data:
        raise ValueError("missing required field")
    if "bmax_cutoff" not in data or "threshold_range" not in data:
        raise ValueError("missing required field")

    raw_edges = data["bin_edges"]
    if not isinstance(raw_edges, list) or len(raw_edges) < 2:
        raise ValueError("invalid bin_edges")
    edges = []
    previous = None
    for raw_edge in raw_edges:
        edge = _to_float(raw_edge)
        if previous is not None and not (edge > previous):
            raise ValueError("bin_edges are not strictly increasing")
        edges.append(edge)
        previous = edge
    bin_count = len(edges) - 1

    cutoff = _to_float(data["bmax_cutoff"])
    if not (0.0 < cutoff < 1.0):
        raise ValueError("invalid bmax_cutoff")

    raw_range = data["threshold_range"]
    if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
        raise ValueError("invalid threshold_range")
    lo = _to_float(raw_range[0])
    hi = _to_float(raw_range[1])
    if lo > hi:
        raise ValueError("invalid threshold_range ordering")

    raw_tiles = data["tiles"]
    if not isinstance(raw_tiles, list) or len(raw_tiles) == 0:
        raise ValueError("invalid tiles")

    tiles = []
    for raw_tile in raw_tiles:
        if not isinstance(raw_tile, dict):
            raise ValueError("invalid tile")
        if ("counts" not in raw_tile or "valid_pixels" not in raw_tile
                or "tile_pixels" not in raw_tile):
            raise ValueError("missing tile field")

        raw_counts = raw_tile["counts"]
        if not isinstance(raw_counts, list) or len(raw_counts) != bin_count:
            raise ValueError("incompatible counts length")
        counts = []
        for raw_count in raw_counts:
            count = _to_float(raw_count)
            if count < 0.0:
                raise ValueError("negative count")
            counts.append(count)

        valid_pixels = _to_int(raw_tile["valid_pixels"])
        tile_pixels = _to_int(raw_tile["tile_pixels"])
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("invalid pixel counts")

        tiles.append({
            "counts": counts,
            "valid_pixels": valid_pixels,
            "tile_pixels": tile_pixels,
        })

    return edges, bin_count, tiles, cutoff, lo, hi


def _histogram_stats(counts, centers):
    total = math.fsum(counts)
    if not math.isfinite(total) or total <= 0.0:
        return None

    positive_bins = 0
    for count in counts:
        if count > 0.0:
            positive_bins += 1
    if positive_bins < 2:
        return None

    reference = centers[0]
    shifted_centers = [center - reference for center in centers]
    n_bins = len(counts)

    prefix_counts = [0.0] * n_bins
    prefix_weighted = [0.0] * n_bins
    running_count = 0.0
    running_weighted = 0.0
    for index in range(n_bins):
        count = counts[index]
        shifted = shifted_centers[index]
        running_count += count
        running_weighted += count * shifted
        prefix_counts[index] = running_count
        prefix_weighted[index] = running_weighted

    mean_shifted = running_weighted / total
    variance = math.fsum(
        counts[index] * (shifted_centers[index] - mean_shifted) ** 2
        for index in range(n_bins)
    ) / total

    if not math.isfinite(variance) or variance <= 0.0:
        return None

    return {
        "total": total,
        "prefix_counts": prefix_counts,
        "prefix_weighted": prefix_weighted,
        "total_weighted": running_weighted,
        "std": math.sqrt(variance),
    }


def _eta_for_split(split, stats):
    total = stats["total"]
    class0_count = stats["prefix_counts"][split]
    class1_count = total - class0_count
    if class0_count <= 0.0 or class1_count <= 0.0:
        return None

    weighted0 = stats["prefix_weighted"][split]
    weighted1 = stats["total_weighted"] - weighted0
    mean0 = weighted0 / class0_count
    mean1 = weighted1 / class1_count
    z = (mean0 - mean1) / stats["std"]
    eta = (class0_count / total) * (class1_count / total) * z * z
    if not math.isfinite(eta):
        return None
    return eta


def compute_bmax(counts, centers, candidates):
    stats = _histogram_stats(counts, centers)
    if stats is None:
        return None

    best = None
    for split in candidates:
        eta = _eta_for_split(split, stats)
        if eta is None:
            continue
        if best is None or eta > best:
            best = eta
    return best


def compute_otsu(counts, centers, candidates):
    stats = _histogram_stats(counts, centers)
    if stats is None:
        return None

    best_eta = None
    for split in candidates:
        eta = _eta_for_split(split, stats)
        if eta is None:
            continue
        if best_eta is None or eta > best_eta:
            best_eta = eta
    if best_eta is None:
        return None

    tolerance_limit = best_eta - 1e-12
    for split in candidates:
        eta = _eta_for_split(split, stats)
        if eta is not None and eta >= tolerance_limit:
            return split, eta

    return None


def solve(parsed):
    edges, bin_count, tiles, cutoff, lo, hi = parsed
    centers = [(edges[index] + edges[index + 1]) / 2.0
               for index in range(bin_count)]
    candidates = [split for split in range(bin_count - 1)
                  if lo <= edges[split + 1] <= hi]

    tile_bmax = []
    selected = []
    for index, tile in enumerate(tiles):
        if 2 * tile["valid_pixels"] >= tile["tile_pixels"]:
            bmax = compute_bmax(tile["counts"], centers, candidates)
        else:
            bmax = None

        if bmax is not None and not math.isfinite(bmax):
            bmax = None
        tile_bmax.append(bmax)

        if bmax is not None and bmax > cutoff:
            selected.append(index)

    if not selected:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": [None if value is None else float(value)
                          for value in tile_bmax],
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [0.0] * bin_count
    for tile_index in selected:
        counts = tiles[tile_index]["counts"]
        for bin_index in range(bin_count):
            pooled[bin_index] += counts[bin_index]

    otsu = compute_otsu(pooled, centers, candidates)
    if otsu is None:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": [None if value is None else float(value)
                          for value in tile_bmax],
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    split_index, criterion = otsu
    return {
        "status": "OK",
        "tile_bmax": [None if value is None else float(value)
                      for value in tile_bmax],
        "selected_tiles": [int(index) for index in selected],
        "split_index": int(split_index),
        "threshold": float(edges[split_index + 1]),
        "criterion": float(criterion),
    }


def main():
    try:
        raw_text = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw_text)
        parsed = parse_input(data)
        result = solve(parsed)
    except Exception:
        result = invalid_result()

    try:
        output = json.dumps(result, allow_nan=False)
    except (TypeError, ValueError):
        output = json.dumps(invalid_result(), allow_nan=False)

    Path("result.json").write_text(output, encoding="utf-8")


if __name__ == "__main__":
    main()
