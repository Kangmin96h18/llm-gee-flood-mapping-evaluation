"""Harris W0：四叉树筛选合格区域，成功的 KI 阈值按普通算术平均汇总。"""

from collections import deque
import math
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.special import ndtr
from config import BOUNDS, HEIGHT, TRANSFORM, WIDTH

SHAPE = (HEIGHT, WIDTH)
EDGES = -40 + np.arange(257, dtype=np.float64) * (50 / 256)
CENTRES = (EDGES[:-1] + EDGES[1:]) / 2
THRESHOLD_RANGE = (-30, -5)



def histogram(values):
    """Match fixedHistogram(-40, 10, 256, false), excluding the upper edge."""
    values = np.asarray(values, dtype=np.float64).ravel()
    samples = values[np.isfinite(values) & (values >= -40) & (values < 10)]
    return np.histogram(samples, bins=256, range=(-40, 10))[0].astype(np.int64)


def _inspect_ki(counts):
    try:
        counts = np.asarray(counts, dtype=np.float64)
    except (TypeError, ValueError):
        return None, "invalid-histogram"
    if counts.ndim != 1:
        return None, "invalid-histogram"
    if counts.size < 4:
        return None, "empty-histogram"
    if not np.isfinite(counts).all():
        return None, "invalid-histogram"
    if (counts < 0).any():
        return None, "degenerate-histogram"
    if counts.size != 256:
        return None, "histogram-bin-count-mismatch"
    return counts, None


def _fit_ki_mixture(counts):
    result = dict(reason=None, ad=None, bc=None, sr=None)
    counts, bad = _inspect_ki(counts)
    if bad:
        result["reason"] = bad
        return result
    total = float(counts.sum())
    if np.count_nonzero(counts) < 2 or total <= 0 or not math.isfinite(total):
        result["reason"] = "degenerate-histogram"
        return result
    probabilities = counts / total
    xs = CENTRES
    total_moment = float(np.sum(probabilities * xs))
    weights = np.cumsum(probabilities)[:-1]
    moments = np.cumsum(probabilities * xs)[:-1]
    eligible = (weights > 0) & (weights < 1)
    if not eligible.any():
        result["reason"] = "degenerate-histogram"
        return result
    between = np.full(255, -np.inf)
    between[eligible] = ((total_moment * weights[eligible] - moments[eligible]) ** 2
                         / (weights[eligible] * (1 - weights[eligible])))
    split = int(np.argmax(between)) + 1
    weight = float(probabilities[:split].sum())
    mean1 = float(np.sum(probabilities[:split] * xs[:split]) / weight)
    mean2 = float(np.sum(probabilities[split:] * xs[split:]) / (1 - weight))
    variance_floor = (50 / 256) ** 2
    var1 = max(variance_floor, float(np.sum(probabilities[:split] * (xs[:split] - mean1) ** 2) / weight))
    var2 = max(variance_floor, float(np.sum(probabilities[split:] * (xs[split:] - mean2) ** 2) / (1 - weight)))
    old_likelihood = -math.inf
    converged = False
    for _ in range(100):
        log1 = math.log(weight) - .5 * (math.log(2 * math.pi * var1) + (xs - mean1) ** 2 / var1)
        log2 = math.log(1 - weight) - .5 * (math.log(2 * math.pi * var2) + (xs - mean2) ** 2 / var2)
        responsibility = np.exp(log1 - np.logaddexp(log1, log2))
        class1 = probabilities * responsibility
        class2 = probabilities * (1 - responsibility)
        n1 = float(class1.sum())
        if not 1e-12 < n1 < 1 - 1e-12:
            result["reason"] = "degenerate-mixture"
            break
        weight = n1
        mean1 = float(np.sum(class1 * xs) / weight)
        mean2 = float(np.sum(class2 * xs) / (1 - weight))
        var1 = max(variance_floor, float(np.sum(class1 * xs * xs) / weight - mean1 * mean1))
        var2 = max(variance_floor, float(np.sum(class2 * xs * xs) / (1 - weight) - mean2 * mean2))
        log1 = math.log(weight) - .5 * (math.log(2 * math.pi * var1) + (xs - mean1) ** 2 / var1)
        log2 = math.log(1 - weight) - .5 * (math.log(2 * math.pi * var2) + (xs - mean2) ** 2 / var2)
        likelihood = float(np.sum(probabilities * np.logaddexp(log1, log2)))
        if abs(likelihood - old_likelihood) <= 1e-7:
            converged = True
            break
        old_likelihood = likelihood
    if mean1 > mean2:
        mean1, mean2, var1, var2, weight = mean2, mean1, var2, var1, 1 - weight
    result["ad"] = math.sqrt(2) * (mean2 - mean1) / math.sqrt(var1 + var2)
    result["sr"] = min(weight, 1 - weight) / max(weight, 1 - weight)
    fitted = np.maximum(0, weight * np.diff(ndtr((EDGES - mean1) / math.sqrt(var1)))
                        + (1 - weight) * np.diff(ndtr((EDGES - mean2) / math.sqrt(var2))))
    fitted_sum = float(fitted.sum())
    if fitted_sum > 0:
        result["bc"] = min(1.0, float(np.sum(np.sqrt(probabilities * fitted / fitted_sum))))
    elif not result["reason"]:
        result["reason"] = "degenerate-mixture"
    if not converged and not result["reason"]:
        result["reason"] = "mixture-not-converged"
    return result


def ki_quality_reason(fit, histogram_total, valid_pixels, county_pixels):
    if not (math.isfinite(valid_pixels) and math.isfinite(county_pixels)
            and valid_pixels >= 0 and county_pixels >= 0):
        return "invalid-support-counts"
    if valid_pixels < 100:
        return "insufficient-valid-pixels"
    if (valid_pixels / county_pixels if county_pixels else 0) < .5:
        return "low-coverage"
    if fit["reason"]:
        return fit["reason"]
    if histogram_total < valid_pixels * .99:
        return "histogram-range-excludes-data"
    if not fit["ad"] > 2:
        return "low-ad"
    if not fit["bc"] > .99:
        return "low-bc"
    if not fit["sr"] > .1:
        return "low-sr"
    return None


def ki_local_threshold(counts):
    """Empirical KI with class support, separation, peak, and valley gates."""
    result = dict(threshold=None, reason=None)
    counts, bad = _inspect_ki(counts)
    if bad:
        result["reason"] = bad
        return result
    total = float(counts.sum())
    if np.count_nonzero(counts) < 4 or not math.isfinite(total):
        result["reason"] = "degenerate-histogram"
        return result
    smooth = gaussian_filter1d(counts, sigma=2, truncate=4, mode="reflect")
    peaks, _ = find_peaks(smooth, prominence=float(smooth.max()) * .01)
    if peaks.size < 2:
        result["reason"] = "no-two-populations"
        return result
    probabilities = counts / total
    total_moment = float(np.sum(probabilities * CENTRES))
    total_square = float(np.sum(probabilities * CENTRES * CENTRES))
    weight = moment = square = 0.0
    best = math.inf
    for i in range(255):
        probability, x = float(probabilities[i]), float(CENTRES[i])
        weight += probability
        moment += probability * x
        square += probability * x * x
        if weight < .01 or weight > .99 or not 0 < weight < 1:
            continue
        mean1 = moment / weight
        mean2 = (total_moment - moment) / (1 - weight)
        var1 = square / weight - mean1 * mean1
        var2 = (total_square - square) / (1 - weight) - mean2 * mean2
        if not (var1 > 0 and var2 > 0):
            continue
        score = (1 + weight * math.log(var1) + (1 - weight) * math.log(var2)
                 - 2 * (weight * math.log(weight) + (1 - weight) * math.log(1 - weight)))
        separation = math.sqrt(2) * (mean2 - mean1) / math.sqrt(var1 + var2)
        threshold = float(EDGES[i + 1])
        if not math.isfinite(score) or threshold < -30 or threshold > -5 or not separation > 2:
            continue
        left, right = peaks[peaks <= i], peaks[peaks > i]
        if not left.size or not right.size:
            continue
        if smooth[i] > .8 * min(float(smooth[left].max()), float(smooth[right].max())):
            continue
        if score < best:
            best = score
            result["threshold"] = threshold
    if result["threshold"] is None:
        result["reason"] = "no-defensible-split"
    return result


def assess_ki(counts, valid_pixels, county_pixels):
    fit = _fit_ki_mixture(counts)
    inspected, bad = _inspect_ki(counts)
    total = 0 if bad else float(inspected.sum())
    reason = ki_quality_reason(fit, total, valid_pixels, county_pixels)
    result = dict(quality_ok=reason is None, reason=reason, threshold=None,
                  threshold_status="QUALITY_REJECTED")
    for key in ("ad", "bc", "sr"):
        value = fit[key]
        result[key] = float(value) if value is not None and math.isfinite(value) else None
    if reason is None:
        result.update(ki_local_threshold(counts))
        result["threshold_status"] = "OK" if result["threshold"] is not None else "NO_VALID_SPLIT"
    return result


def mean_ki_threshold(records):
    result = dict(status="NO_VALID_TILE", threshold=None, selected_count=0,
                  min_threshold=None, max_threshold=None, std_threshold=None)
    thresholds = [float(r["threshold"]) for r in records if r and r.get("quality_ok") is True
                  and r.get("threshold_status") == "OK" and r.get("threshold") is not None
                  and math.isfinite(r["threshold"])]
    if thresholds:
        mean = sum(thresholds) / len(thresholds)
        variance = sum((threshold - mean) ** 2 for threshold in thresholds) / len(thresholds)
        result.update(status="OK", threshold=mean, selected_count=len(thresholds),
                      min_threshold=min(thresholds), max_threshold=max(thresholds),
                      std_threshold=math.sqrt(variance))
    return result


def _make_node(node_id, parent, x, y, size, depth, bounds):
    clipped = [max(x, bounds[0]), max(y - size, bounds[1]),
               min(x + size, bounds[2]), min(y, bounds[3])]
    if clipped[0] >= clipped[2] or clipped[1] >= clipped[3]:
        return None
    return dict(id=node_id, parent=parent, x=x, y=y, size=size, depth=depth, bounds=clipped)


def make_ki_roots(bounds=BOUNDS, size=20000):
    nodes = []
    node_id = 0
    y = math.ceil(bounds[3] / size) * size
    while y > bounds[1]:
        x = math.floor(bounds[0] / size) * size
        while x < bounds[2]:
            node = _make_node("K" + str(node_id), None, x, y, size, 0, bounds)
            if node:
                nodes.append(node)
            node_id += 1
            x += size
        y -= size
    return nodes


def split_node(node, bounds=BOUNDS):
    half = node["size"] / 2
    children = []
    for i, (dx, dy) in enumerate(((0, 0), (half, 0), (0, -half), (half, -half))):
        child = _make_node(node["id"] + "." + str(i), node["id"], node["x"] + dx,
                           node["y"] + dy, half, node["depth"] + 1, bounds)
        if child:
            children.append(child)
    return children


def node_slices(node):
    xmin, ymin, xmax, ymax = node["bounds"]
    return (slice(round((BOUNDS[3] - ymax) / 10), round((BOUNDS[3] - ymin) / 10)),
            slice(round((xmin - BOUNDS[0]) / 10), round((xmax - BOUNDS[0]) / 10)))


def _arrays(values, county, fixed_grid=False):
    values = np.asarray(values, dtype=np.float64)
    county = np.asarray(county)
    if values.ndim != 2 or values.shape != county.shape:
        raise ValueError("VV and county arrays must have matching two-dimensional shapes")
    if county.dtype != np.dtype(bool):
        raise ValueError("County mask must be boolean")
    if fixed_grid and values.shape != SHAPE:
        raise ValueError("Adaptive selection requires the fixed 4096 by 4096 EPSG:5070 window")
    return values, county


def _walk(values, county):
    values, county = _arrays(values, county, fixed_grid=True)
    valid = county & np.isfinite(values)
    queue = deque(make_ki_roots())
    min_size = 1250
    records, selected = [], []
    while queue:
        node = queue.popleft()
        rows, columns = node_slices(node)
        county_pixels = int(np.count_nonzero(county[rows, columns]))
        node_valid = valid[rows, columns]
        valid_pixels = int(np.count_nonzero(node_valid))
        counts = None
        if county_pixels == 0 or valid_pixels == 0:
            decision = dict(accepted=False, reason="outside_county" if county_pixels == 0 else "no_valid_pixels")
        else:
            counts = histogram(values[rows, columns][node_valid])
            decision = assess_ki(counts, valid_pixels, county_pixels)
            decision["accepted"] = decision["quality_ok"]
        record = dict(id=node["id"], parent=node["parent"], depth=node["depth"],
                      size_m=node["size"], bounds=node["bounds"], valid_pixels=valid_pixels,
                      county_pixels=county_pixels, selected=1 if decision["accepted"] else 0)
        record.update(decision)
        if decision["accepted"]:
            record["state"] = "selected"
            selected.append(dict(node=node, counts=counts, decision=decision))
        elif node["size"] > min_size and county_pixels > 0 and valid_pixels > 0:
            record["state"] = "split"
            queue.extend(split_node(node))
        else:
            record["state"] = "rejected"
        records.append(record)
    return records, selected


def choose_ki(values, county):
    """Select terminal 20 km to 1.25 km nodes and average successful KI thresholds."""
    records, selected = _walk(values, county)
    result = mean_ki_threshold([entry["decision"] for entry in selected])
    result.update(quality_selected_count=len(selected), examined_nodes=len(records),
                  aggregation="ordinary_arithmetic_mean_of_successful_terminal_thresholds",
                  nodes=records, selected_nodes=[entry["node"]["id"] for entry in selected])
    return result
