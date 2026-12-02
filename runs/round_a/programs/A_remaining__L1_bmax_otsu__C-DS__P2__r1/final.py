import json
import math
from pathlib import Path


def is_number(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return False
    try:
        return math.isfinite(float(x))
    except (OverflowError, ValueError):
        return False


def is_integer_like(x):
    if isinstance(x, bool):
        return False
    if isinstance(x, int):
        return True
    if isinstance(x, float):
        return math.isfinite(x) and x.is_integer()
    return False


def invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def validate_input(data):
    if not isinstance(data, dict):
        return False

    required = ("bin_edges", "tiles", "bmax_cutoff", "threshold_range")
    if any(k not in data for k in required):
        return False

    bin_edges = data["bin_edges"]
    tiles = data["tiles"]
    cutoff = data["bmax_cutoff"]
    threshold_range = data["threshold_range"]

    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return False
    if not all(is_number(e) for e in bin_edges):
        return False
    for i in range(len(bin_edges) - 1):
        if not (bin_edges[i] < bin_edges[i + 1]):
            return False

    B = len(bin_edges) - 1

    if not isinstance(tiles, list) or len(tiles) == 0:
        return False

    for tile in tiles:
        if not isinstance(tile, dict):
            return False
        if any(k not in tile for k in ("counts", "valid_pixels", "tile_pixels")):
            return False

        counts = tile["counts"]
        valid_pixels = tile["valid_pixels"]
        tile_pixels = tile["tile_pixels"]

        if not isinstance(counts, list) or len(counts) != B:
            return False
        for c in counts:
            if not is_number(c):
                return False
            if float(c) < 0.0:
                return False

        if not is_integer_like(valid_pixels) or not is_integer_like(tile_pixels):
            return False

        vp = int(valid_pixels)
        tp = int(tile_pixels)
        if tp <= 0 or vp < 0 or vp > tp:
            return False

    if not is_number(cutoff):
        return False
    cf = float(cutoff)
    if not (0.0 < cf < 1.0):
        return False

    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return False
    if not all(is_number(x) for x in threshold_range):
        return False
    if not (threshold_range[0] <= threshold_range[1]):
        return False

    return True


def histogram_stats(counts, centers):
    positive_bins = sum(1 for c in counts if c > 0.0)
    if positive_bins < 2:
        return None

    total = math.fsum(counts)
    if total == 0.0 or not math.isfinite(total):
        return None

    mean = math.fsum(c * x for c, x in zip(counts, centers)) / total
    variance = math.fsum(c * (x - mean) * (x - mean) for c, x in zip(counts, centers)) / total

    if not (variance > 0.0) or not math.isfinite(variance):
        return None

    return total, mean, variance


def compute_etas(counts, centers, candidates, stats):
    total, _mean, variance = stats
    B = len(counts)

    pref_n = [0.0] * (B + 1)
    pref_w = [0.0] * (B + 1)
    pref_pos = [0] * (B + 1)

    for i in range(B):
        c = counts[i]
        x = centers[i]
        pref_n[i + 1] = pref_n[i] + c
        pref_w[i + 1] = pref_w[i] + c * x
        pref_pos[i + 1] = pref_pos[i] + (1 if c > 0.0 else 0)

    suff_n = [0.0] * (B + 1)
    suff_w = [0.0] * (B + 1)

    for i in range(B - 1, -1, -1):
        c = counts[i]
        x = centers[i]
        suff_n[i] = suff_n[i + 1] + c
        suff_w[i] = suff_w[i + 1] + c * x

    total_positive_bins = pref_pos[B]
    etas = []

    for s in candidates:
        pos0 = pref_pos[s + 1]
        pos1 = total_positive_bins - pos0
        if pos0 == 0 or pos1 == 0:
            continue

        n0 = pref_n[s + 1]
        n1 = suff_n[s + 1]
        if n0 <= 0.0 or n1 <= 0.0:
            continue

        w0 = pref_w[s + 1]
        w1 = suff_w[s + 1]

        m0 = w0 / n0
        m1 = w1 / n1

        class_total = n0 + n1
        if class_total <= 0.0:
            continue

        p0 = n0 / class_total
        p1 = n1 / class_total
        diff = m0 - m1

        eta = p0 * p1 * diff * diff / variance
        if math.isfinite(eta):
            etas.append((s, eta))

    return etas


def compute_bmax(counts, centers, candidates):
    if not candidates:
        return None

    stats = histogram_stats(counts, centers)
    if stats is None:
        return None

    etas = compute_etas(counts, centers, candidates, stats)
    if not etas:
        return None

    return max(eta for _s, eta in etas)


def solve(data):
    raw_edges = data["bin_edges"]
    B = len(raw_edges) - 1

    edge_floats = [float(e) for e in raw_edges]
    raw_centers = [(edge_floats[i] + edge_floats[i + 1]) / 2.0 for i in range(B)]

    if B > 0:
        origin = raw_centers[0]
        scale = max(abs(x - origin) for x in raw_centers)
        if scale > 0.0 and math.isfinite(scale):
            centers = [(x - origin) / scale for x in raw_centers]
        else:
            centers = [0.0] * B
    else:
        centers = []

    lo = data["threshold_range"][0]
    hi = data["threshold_range"][1]
    candidates = [
        s for s in range(B - 1)
        if lo <= raw_edges[s + 1] <= hi
    ]

    cutoff = float(data["bmax_cutoff"])
    tiles = data["tiles"]

    tile_bmax = []
    for tile in tiles:
        vp = int(tile["valid_pixels"])
        tp = int(tile["tile_pixels"])

        if 2 * vp < tp:
            tile_bmax.append(None)
            continue

        counts = [float(c) for c in tile["counts"]]
        tile_bmax.append(compute_bmax(counts, centers, candidates))

    selected_tiles = [
        i for i, b in enumerate(tile_bmax)
        if b is not None and b > cutoff
    ]

    if not selected_tiles:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    pooled = [
        math.fsum(float(tiles[i]["counts"][j]) for i in selected_tiles)
        for j in range(B)
    ]

    stats = histogram_stats(pooled, centers)
    if stats is None:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    etas = compute_etas(pooled, centers, candidates, stats)
    if not etas:
        return {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }

    eta_max = max(eta for _s, eta in etas)
    chosen_s = None
    chosen_eta = None

    for s, eta in etas:
        if eta >= eta_max - 1e-12:
            chosen_s = s
            chosen_eta = eta
            break

    if chosen_s is None:
        chosen_s = etas[0][0]
        chosen_eta = etas[0][1]

    edge_value = raw_edges[chosen_s + 1]
    if isinstance(edge_value, bool):
        threshold_out = None
    elif isinstance(edge_value, int):
        threshold_out = int(edge_value)
    else:
        threshold_out = float(edge_value)

    return {
        "status": "OK",
        "tile_bmax": tile_bmax,
        "selected_tiles": [int(i) for i in selected_tiles],
        "split_index": int(chosen_s),
        "threshold": threshold_out,
        "criterion": float(chosen_eta),
    }


def main():
    try:
        raw = Path("input.json").read_text(encoding="utf-8")
        data = json.loads(raw)

        if not validate_input(data):
            result = invalid_result()
        else:
            result = solve(data)
    except Exception:
        result = invalid_result()

    Path("result.json").write_text(
        json.dumps(result, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
