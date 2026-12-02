import json
import math
from pathlib import Path


def to_float_finite(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        try:
            f = float(x)
        except OverflowError:
            return None
    elif isinstance(x, float):
        f = x
    else:
        return None
    if math.isfinite(f):
        return f
    return None


def to_int(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        if math.isfinite(x) and x.is_integer():
            return int(x)
    return None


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
        return None

    try:
        bin_edges = data["bin_edges"]
        tiles = data["tiles"]
        cutoff_raw = data["bmax_cutoff"]
        threshold_range = data["threshold_range"]
    except KeyError:
        return None

    if not isinstance(bin_edges, list) or len(bin_edges) < 2:
        return None

    edges_o = []
    edges_f = []
    for e in bin_edges:
        f = to_float_finite(e)
        if f is None:
            return None
        edges_o.append(e)
        edges_f.append(f)

    for i in range(len(edges_f) - 1):
        if not (edges_f[i] < edges_f[i + 1]):
            return None

    cutoff = to_float_finite(cutoff_raw)
    if cutoff is None or not (0.0 < cutoff < 1.0):
        return None

    if not isinstance(threshold_range, list) or len(threshold_range) != 2:
        return None
    lo = to_float_finite(threshold_range[0])
    hi = to_float_finite(threshold_range[1])
    if lo is None or hi is None or lo > hi:
        return None

    if not isinstance(tiles, list) or len(tiles) == 0:
        return None

    B = len(edges_f) - 1
    tiles_data = []

    for tile in tiles:
        if not isinstance(tile, dict):
            return None
        if "counts" not in tile or "valid_pixels" not in tile or "tile_pixels" not in tile:
            return None

        counts = tile["counts"]
        if not isinstance(counts, list) or len(counts) != B:
            return None

        cs = []
        for c in counts:
            f = to_float_finite(c)
            if f is None or f < 0.0:
                return None
            cs.append(f)

        valid_pixels = to_int(tile["valid_pixels"])
        tile_pixels = to_int(tile["tile_pixels"])
        if valid_pixels is None or tile_pixels is None:
            return None
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            return None

        tiles_data.append((cs, valid_pixels, tile_pixels))

    return edges_f, edges_o, tiles_data, cutoff, lo, hi


def prepare_hist(counts, centers):
    total = math.fsum(counts)
    if total == 0.0:
        return None

    positive_bins = 0
    for c in counts:
        if c > 0.0:
            positive_bins += 1

    if positive_bins < 2:
        return None

    sx = math.fsum(c * x for c, x in zip(counts, centers))
    mean = sx / total
    var = math.fsum(c * (x - mean) * (x - mean) for c, x in zip(counts, centers)) / total

    if var <= 0.0:
        return None

    return total, sx, var


def candidate_etas(counts, centers, edges_f, lo, hi, total, sx, var):
    B = len(counts)
    etas = []
    pref_c = 0.0
    pref_sx = 0.0

    for s in range(B - 1):
        c = counts[s]
        pref_c += c
        pref_sx += c * centers[s]

        edge = edges_f[s + 1]
        if edge < lo or edge > hi:
            continue

        w0 = pref_c
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        sx0 = pref_sx
        sx1 = sx - sx0
        m0 = sx0 / w0
        m1 = sx1 / w1
        diff = m0 - m1
        eta = (w0 / total) * (w1 / total) * diff * diff / var
        etas.append((s, eta))

    return etas


def otsu_split(pooled, centers, edges_f, edges_o, lo, hi):
    prep = prepare_hist(pooled, centers)
    if prep is None:
        return None

    total, sx, var = prep
    B = len(pooled)
    best_eta = -math.inf
    candidates = []
    pref_c = 0.0
    pref_sx = 0.0

    for s in range(B - 1):
        c = pooled[s]
        pref_c += c
        pref_sx += c * centers[s]

        edge = edges_f[s + 1]
        if edge < lo or edge > hi:
            continue

        w0 = pref_c
        w1 = total - w0
        if w0 <= 0.0 or w1 <= 0.0:
            continue

        sx0 = pref_sx
        sx1 = sx - sx0
        m0 = sx0 / w0
        m1 = sx1 / w1
        diff = m0 - m1
        eta = (w0 / total) * (w1 / total) * diff * diff / var

        candidates.append((s, eta))
        if eta > best_eta:
            best_eta = eta

    if not candidates:
        return None

    for s, eta in candidates:
        if eta >= best_eta - 1e-12:
            return s, eta, edges_o[s + 1]

    s, eta = candidates[0]
    return s, eta, edges_o[s + 1]


def main():
    data = json.loads(Path("input.json").read_text(encoding="utf-8"))
    validated = validate_input(data)

    if validated is None:
        result = invalid_result()
        Path("result.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        return

    edges_f, edges_o, tiles_data, cutoff, lo, hi = validated
    B = len(edges_f) - 1

    centers = []
    for i in range(B):
        a = edges_f[i]
        b = edges_f[i + 1]
        centers.append(a + (b - a) / 2.0)

    tile_bmax = []
    selected = []

    for idx, (counts, valid_pixels, tile_pixels) in enumerate(tiles_data):
        if 2 * valid_pixels < tile_pixels:
            tile_bmax.append(None)
            continue

        prep = prepare_hist(counts, centers)
        if prep is None:
            tile_bmax.append(None)
            continue

        total, sx, var = prep
        etas = candidate_etas(counts, centers, edges_f, lo, hi, total, sx, var)

        if not etas:
            tile_bmax.append(None)
            continue

        bmax = max(eta for _, eta in etas)
        if not math.isfinite(bmax):
            tile_bmax.append(None)
            continue

        if bmax == 0.0:
            bmax = 0.0

        tile_bmax.append(float(bmax))
        if bmax > cutoff:
            selected.append(idx)

    if not selected:
        result = {
            "status": "NO_BIMODAL_TILE",
            "tile_bmax": tile_bmax,
            "selected_tiles": [],
            "split_index": None,
            "threshold": None,
            "criterion": None,
        }
    else:
        pooled = [0.0] * B
        for idx in selected:
            counts = tiles_data[idx][0]
            for i, c in enumerate(counts):
                pooled[i] += c

        otsu = otsu_split(pooled, centers, edges_f, edges_o, lo, hi)

        if otsu is None:
            result = {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": tile_bmax,
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
        else:
            s, eta, threshold = otsu
            result = {
                "status": "OK",
                "tile_bmax": tile_bmax,
                "selected_tiles": selected,
                "split_index": int(s),
                "threshold": threshold,
                "criterion": float(eta),
            }

    Path("result.json").write_text(
        json.dumps(result, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
