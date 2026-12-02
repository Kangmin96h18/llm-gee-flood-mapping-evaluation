"""Harris W0：自适应 BO 分块与 CD 负变化统计；共享原 10 m 网格和去斑像元。"""

from collections import deque
import math
import numpy as np
from config import BOUNDS
from thresholds import EDGES, THRESHOLD_RANGE, _arrays, _make_node, histogram, node_slices, split_node



def otsu_candidates(counts, edges=EDGES, threshold_range=THRESHOLD_RANGE):
    counts = np.asarray(counts, dtype=np.float64)
    edges = np.asarray(edges, dtype=np.float64)
    limits = np.asarray(threshold_range, dtype=np.float64)
    if counts.ndim != 1 or counts.size < 1 or edges.shape != (counts.size + 1,):
        raise ValueError("Invalid histogram dimensions")
    if (not np.isfinite(counts).all() or (counts < 0).any()
            or not np.isfinite(edges).all() or (np.diff(edges) <= 0).any()):
        raise ValueError("Invalid histogram counts or edges")
    if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] > limits[1]:
        raise ValueError("Invalid inclusive threshold range")
    if np.count_nonzero(counts) < 2:
        return []
    centres = (edges[:-1] + edges[1:]) / 2
    total = sum(float(c) for c in counts)
    moment = sum(float(c) * float(x) for c, x in zip(counts, centres))
    mean = moment / total
    variance = sum(float(c) * (float(x) - mean) ** 2 for c, x in zip(counts, centres)) / total
    candidates = []
    n0 = sx0 = 0.0
    for i in range(counts.size - 1):
        n0 += float(counts[i])
        sx0 += float(counts[i]) * float(centres[i])
        n1 = total - n0
        threshold = float(edges[i + 1])
        if n0 <= 0 or n1 <= 0 or threshold < limits[0] or threshold > limits[1]:
            continue
        mean0, mean1 = sx0 / n0, (mean * total - sx0) / n1
        eta = (n0 / total) * (n1 / total) * (mean0 - mean1) ** 2 / variance
        candidates.append(dict(split_index=i, threshold=threshold, criterion=eta))
    return candidates


def assess_bo_node(stat, tile_pixels, edges=EDGES, threshold_range=THRESHOLD_RANGE, cutoff=.65):
    eligible = stat["valid_pixels"] * 2 >= tile_pixels
    splits = otsu_candidates(stat["counts"], edges, threshold_range) if eligible else []
    bmax = max((s["criterion"] for s in splits), default=None)
    accepted = bmax is not None and bmax > cutoff
    reason = ("less_than_half_valid" if not eligible else "undefined_bimodality" if bmax is None
              else None if accepted else "low_bmax")
    return dict(accepted=accepted, bmax=bmax, reason=reason)


def pool_bo_nodes(nodes, edges=EDGES, threshold_range=THRESHOLD_RANGE):
    pooled = np.zeros(len(edges) - 1, dtype=np.float64)
    for node in nodes:
        pooled += node["counts"]
    result = dict(status="NO_BIMODAL_TILE", threshold=None, split_index=None, criterion=None,
                  selected_count=len(nodes), pooled_histogram_counts=pooled.tolist())
    if nodes:
        candidates = otsu_candidates(pooled, edges, threshold_range)
        best = max((c["criterion"] for c in candidates), default=-math.inf)
        for candidate in candidates:
            if candidate["criterion"] >= best - 1e-12:
                result.update(candidate, status="OK")
                break
    return result


def make_bo_roots(bounds=BOUNDS, size=5120):
    nodes = []
    y = bounds[3]
    while y > bounds[1]:
        x = bounds[0]
        while x < bounds[2]:
            nodes.append(_make_node("B" + str(len(nodes)), None, x, y, size, 0, bounds))
            x += size
        y -= size
    return nodes


def change_stats(pre, post, county):
    """Population statistics of finite county D=post-pre, with threshold mean-1.5*std."""
    pre, county = _arrays(pre, county)
    post, _ = _arrays(post, county)
    valid = county & np.isfinite(pre) & np.isfinite(post)
    difference = post[valid] - pre[valid]
    n = int(difference.size)
    sum_d = float(difference.sum(dtype=np.float64))
    sum_d2 = float(np.sum(difference * difference, dtype=np.float64))
    result = dict(status="NO_VALID_PIXELS", mean=None, std=None, threshold=None,
                  n=n, sum_d=sum_d, sum_d2=sum_d2)
    if n:
        mean = sum_d / n
        std = math.sqrt(max(sum_d2 / n - mean * mean, 0))
        result.update(status="OK", mean=mean, std=std, threshold=mean - 1.5 * std)
    return result


def _walk_bo(values, county):
    values, county = _arrays(values, county, fixed_grid=True)
    valid = county & np.isfinite(values)
    queue = deque(make_bo_roots())
    min_size = 1280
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
            stat = dict(counts=counts, valid_pixels=valid_pixels, county_pixels=county_pixels)
            decision = assess_bo_node(stat, (node["size"] / 10) ** 2)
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


def choose_bo(values, county):
    """Pool accepted terminal 512, 256, or 128 pixel tile histograms, then apply Otsu."""
    records, selected = _walk_bo(values, county)
    result = pool_bo_nodes(selected)
    result.update(examined_nodes=len(records), tile_sizes_pixels=[512, 256, 128],
                  aggregation="sum_selected_terminal_histograms_then_otsu",
                  nodes=records, selected_nodes=[entry["node"]["id"] for entry in selected])
    return result
