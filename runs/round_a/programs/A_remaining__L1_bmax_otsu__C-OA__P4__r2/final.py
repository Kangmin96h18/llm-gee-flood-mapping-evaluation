import json
import math
import numpy as np


def invalid_result():
    return {"status": "INVALID_INPUT", "tile_bmax": None,
            "selected_tiles": None, "split_index": None,
            "threshold": None, "criterion": None}


def solve(data):
    try:
        edges_in = data['bin_edges']
        tiles = data['tiles']
        limits = data['threshold_range']
        cutoff = data['bmax_cutoff']
        if not isinstance(edges_in, list) or len(edges_in) < 2:
            return invalid_result()
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in edges_in):
            return invalid_result()
        if not all(a < b for a, b in zip(edges_in, edges_in[1:])):
            return invalid_result()
        if not isinstance(tiles, list) or not tiles:
            return invalid_result()
        if len(limits) != 2 or not all(math.isfinite(v) for v in limits) or limits[0] > limits[1]:
            return invalid_result()
        if not math.isfinite(cutoff) or not 0 < cutoff < 1:
            return invalid_result()
        b = len(edges_in) - 1
        arrays = []
        eligible = []
        for tile in tiles:
            counts = tile['counts']
            valid = tile['valid_pixels']
            total = tile['tile_pixels']
            if not isinstance(counts, list) or len(counts) != b:
                return invalid_result()
            if not all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in counts):
                return invalid_result()
            if not isinstance(valid, int) or not isinstance(total, int) or not 0 <= valid <= total or total <= 0:
                return invalid_result()
            arrays.append(np.asarray(counts, dtype=np.longdouble))
            eligible.append(2 * valid >= total)
    except (KeyError, TypeError, ValueError, OverflowError):
        return invalid_result()

    edges = np.asarray(edges_in, dtype=np.longdouble)
    centres = edges[:-1] / 2 + edges[1:] / 2
    # Shifting the coordinate origin reduces loss of precision in the moments.
    x = centres - centres[0]
    candidates = np.array([s for s in range(b - 1)
                           if limits[0] <= edges_in[s + 1] <= limits[1]], dtype=np.int64)

    def scores(counts):
        if len(candidates) == 0 or np.count_nonzero(counts > 0) < 2:
            return None
        w = counts / np.max(counts)
        left = np.cumsum(w, dtype=np.longdouble)
        right = np.cumsum(w[::-1], dtype=np.longdouble)[::-1]
        total = left[-1]
        mean = np.sum(w * x, dtype=np.longdouble) / total
        variance = np.sum(w * (x - mean) ** 2, dtype=np.longdouble) / total
        # Independently accumulate both classes, including a very small tail.
        moment_left = np.cumsum(w * x, dtype=np.longdouble)
        moment_right = np.cumsum((w * x)[::-1], dtype=np.longdouble)[::-1]
        s = candidates[(left[candidates] > 0) & (right[candidates + 1] > 0)]
        if len(s) == 0:
            return None
        c0, c1 = left[s], right[s + 1]
        difference = moment_left[s] / c0 - moment_right[s + 1] / c1
        values = (c0 / total) * (c1 / total) * difference ** 2 / variance
        return s, values

    bmax = []
    selected = []
    for i, counts in enumerate(arrays):
        computed = scores(counts) if eligible[i] else None
        if computed is None:
            bmax.append(None)
        else:
            value = np.max(computed[1])
            bmax.append(float(value))
            if value > np.longdouble(cutoff):
                selected.append(i)

    result = {"status": "NO_BIMODAL_TILE", "tile_bmax": bmax,
              "selected_tiles": selected, "split_index": None,
              "threshold": None, "criterion": None}
    if not selected:
        return result
    pooled = np.zeros(b, dtype=np.longdouble)
    for i in selected:
        pooled += arrays[i]
    indices, values = scores(pooled)
    maximum = np.max(values)
    winner = int(np.flatnonzero(values >= maximum - np.longdouble('1e-12'))[0])
    split = int(indices[winner])
    result.update(status='OK', split_index=split,
                  threshold=edges_in[split + 1], criterion=float(values[winner]))
    return result


def main():
    with open('input.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    result = solve(data)
    with open('result.json', 'w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False)


if __name__ == '__main__':
    main()
