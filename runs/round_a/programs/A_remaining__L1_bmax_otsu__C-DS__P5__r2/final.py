import json
import math
from pathlib import Path


def _is_number(v):
    if isinstance(v, bool):
        return False
    if isinstance(v, int):
        try:
            return math.isfinite(float(v))
        except (OverflowError, ValueError):
            return False
    if isinstance(v, float):
        return math.isfinite(v)
    return False


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _invalid_result():
    return {
        "status": "INVALID_INPUT",
        "tile_bmax": None,
        "selected_tiles": None,
        "split_index": None,
        "threshold": None,
        "criterion": None,
    }


def _validate(data):
    if not isinstance(data, dict):
        raise ValueError("input must be an object")

    raw_edges = data["bin_edges"]
    raw_tiles = data["tiles"]
    raw_cutoff = data["bmax_cutoff"]
    raw_range = data["threshold_range"]

    if not isinstance(raw_edges, list) or len(raw_edges) < 2:
        raise ValueError("bad bin_edges")
    if not all(_is_number(e) for e in raw_edges):
        raise ValueError("bad bin_edges")
    edge_values = list(raw_edges)
    edges = [float(e) for e in raw_edges]
    B = len(edges) - 1
    for i in range(B):
        if not (edges[i] < edges[i + 1]):
            raise ValueError("bin_edges must be strictly increasing")

    if not _is_number(raw_cutoff):
        raise ValueError("bad bmax_cutoff")
    cutoff = float(raw_cutoff)
    if not (0.0 < cutoff < 1.0):
        raise ValueError("bmax_cutoff out of range")

    if not isinstance(raw_range, list) or len(raw_range) != 2:
        raise ValueError("bad threshold_range")
    if not all(_is_number(v) for v in raw_range):
        raise ValueError("bad threshold_range")
    lo = float(raw_range[0])
    hi = float(raw_range[1])
    if not (lo <= hi):
        raise ValueError("bad threshold_range")

    if not isinstance(raw_tiles, list) or len(raw_tiles) == 0:
        raise ValueError("tiles must be a non-empty list")

    tiles = []
    for raw_tile in raw_tiles:
        if not isinstance(raw_tile, dict):
            raise ValueError("bad tile")
        raw_counts = raw_tile["counts"]
        raw_valid = raw_tile["valid_pixels"]
        raw_total = raw_tile["tile_pixels"]

        if not isinstance(raw_counts, list) or len(raw_counts) != B:
            raise ValueError("bad counts length")
        if not _is_int(raw_valid) or not _is_int(raw_total):
            raise ValueError("pixel counts must be integers")
        valid_pixels = int(raw_valid)
        tile_pixels = int(raw_total)
        if tile_pixels <= 0 or valid_pixels < 0 or valid_pixels > tile_pixels:
            raise ValueError("bad pixel counts")

        counts = []
        for c in raw_counts:
            if not _is_number(c):
                raise ValueError("bad count")
            cf = float(c)
            if cf < 0.0:
                raise ValueError("negative count")
            counts.append(cf)
        tiles.append((counts, valid_pixels, tile_pixels))

    return edges, edge_values, tiles, cutoff, lo, hi


def _hist_stats(counts, centers):
    total = math.fsum(counts)
    positive = 0
    for c in counts:
        if c > 0.0:
            positive += 1
    if total == 0.0 or positive < 2:
        return None

    weighted = math.fsum(c * x for c, x in zip(counts, centers))
    mean = weighted / total
    var = math.fsum(c * (x - mean) * (x - mean)
                    for c, x in zip(counts, centers)) / total
    return total, weighted, var


def _candidate_etas(counts, centers, candidates, total, weighted, var):
    B = len(counts)
    prefix_counts = [0.0] * (B + 1)
    prefix_weighted = [0.0] * (B + 1)
    for i in range(B):
        prefix_counts[i + 1] = prefix_counts[i] + counts[i]
        prefix_weighted[i + 1] = prefix_weighted[i] + counts[i] * centers[i]

    out = []
    for s in candidates:
        n0 = prefix_counts[s + 1]
        n1 = total - n0
        if n0 <= 0.0 or n1 <= 0.0:
            continue
        w0 = prefix_weighted[s + 1]
        w1 = weighted - w0
        m0 = w0 / n0
        m1 = w1 / n1
        diff = m0 - m1
        eta = (n0 / total) * (n1 / total) * diff * diff / var
        out.append((s, eta))
    return out


def main():
    try:
        data = json.loads(Path("input.json").read_text(encoding="utf-8"))
        edges, edge_values, tiles, cutoff, lo, hi = _validate(data)

        B = len(edges) - 1
        centers = [0.5 * edges[i] + 0.5 * edges[i + 1] for i in range(B)]

        # Work in an affine-scaled centre system for numerical stability.
        # eta is invariant under x -> (x - origin) / scale.
        if B >= 2:
            origin = centers[0]
            scale = centers[-1] - centers[0]
            if math.isfinite(scale) and scale > 0.0:
                centers = [(x - origin) / scale for x in centers]
            else:
                centers = [0.0 for _ in centers]
        else:
            centers = [0.0]

        candidates = [
            s for s in range(B - 1)
            if lo <= edges[s + 1] <= hi
        ]

        if not candidates:
            result = {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": [None] * len(tiles),
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
            Path("result.json").write_text(
                json.dumps(result, allow_nan=False), encoding="utf-8"
            )
            return

        tile_bmax = []
        selected_tiles = []

        for index, (counts, valid_pixels, tile_pixels) in enumerate(tiles):
            if 2 * valid_pixels < tile_pixels:
                tile_bmax.append(None)
                continue

            stats = _hist_stats(counts, centers)
            if stats is None:
                tile_bmax.append(None)
                continue
            total, weighted, var = stats

            if var <= 0.0:
                tile_bmax.append(None)
                continue

            etas = _candidate_etas(
                counts, centers, candidates, total, weighted, var
            )
            if not etas:
                tile_bmax.append(None)
                continue

            bmax = max(e for _, e in etas)
            tile_bmax.append(float(bmax))
            if bmax > cutoff:
                selected_tiles.append(index)

        if not selected_tiles:
            result = {
                "status": "NO_BIMODAL_TILE",
                "tile_bmax": tile_bmax,
                "selected_tiles": [],
                "split_index": None,
                "threshold": None,
                "criterion": None,
            }
            Path("result.json").write_text(
                json.dumps(result, allow_nan=False), encoding="utf-8"
            )
            return

        pooled = [0.0] * B
        for index in selected_tiles:
            counts = tiles[index][0]
            for i in range(B):
                pooled[i] += counts[i]

        pooled_stats = _hist_stats(pooled, centers)
        if pooled_stats is None:
            raise ValueError("undefined pooled histogram")

        total, weighted, var = pooled_stats
        if var <= 0.0:
            raise ValueError("zero pooled variance")

        etas = _candidate_etas(
            pooled, centers, candidates, total, weighted, var
        )
        if not etas:
            raise ValueError("no pooled candidate")

        eta_max = max(e for _, e in etas)
        chosen_s = None
        chosen_eta = None
        for s, eta in etas:
            if eta >= eta_max - 1e-12:
                chosen_s = s
                chosen_eta = eta
                break

        if chosen_s is None:
            raise ValueError("no chosen split")

        result = {
            "status": "OK",
            "tile_bmax": tile_bmax,
            "selected_tiles": [int(i) for i in selected_tiles],
            "split_index": int(chosen_s),
            "threshold": edge_values[chosen_s + 1],
            "criterion": float(chosen_eta),
        }
        Path("result.json").write_text(
            json.dumps(result, allow_nan=False), encoding="utf-8"
        )

    except Exception:
        result = _invalid_result()
        Path("result.json").write_text(
            json.dumps(result, allow_nan=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
