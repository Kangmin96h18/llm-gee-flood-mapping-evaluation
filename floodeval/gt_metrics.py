"""Ground-truth diagnostics on a fixed county/known-truth domain (B11/B13).

This module does not alter code grading, input masks, or reference outputs.
Callers must verify raster CRS, affine transform and dimensions before passing
arrays. A code-check failure does not prevent evaluation of interpretable labels.
"""
from __future__ import annotations

import hashlib
import numpy as np

METRICS = ("precision", "recall", "f1_conditional", "iou_conditional",
           "f1_conservative", "iou_conservative", "accuracy_all", "coverage")
CONDITIONAL = METRICS[:4]


def _labels(value, shape, name):
    array = np.asarray(value)
    if array.shape != shape or not np.isin(array, (0, 1, 2, 255)).all():
        raise ValueError(f"{name} must have the registered shape and interpretable 0/1/2/255 values")
    return array


def _domain(truth, county):
    truth = np.asarray(truth)
    county = np.asarray(county)
    if county.dtype != np.bool_ or county.shape != truth.shape:
        raise ValueError("county must be a boolean array with the ground-truth shape")
    truth = _labels(truth, county.shape, "ground truth")
    return truth, county, county & np.isin(truth, (0, 1))


def _count(prediction, truth, domain):
    classified = domain & np.isin(prediction, (0, 1))
    unknown = domain & ~classified
    return {
        "D": int(domain.sum()), "K": int(classified.sum()),
        "TP": int((classified & (prediction == 1) & (truth == 1)).sum()),
        "FP": int((classified & (prediction == 1) & (truth == 0)).sum()),
        "FN": int((classified & (prediction == 0) & (truth == 1)).sum()),
        "TN": int((classified & (prediction == 0) & (truth == 0)).sum()),
        "U1": int((unknown & (truth == 1)).sum()),
        "U0": int((unknown & (truth == 0)).sum()),
    }, unknown


def _scores(counts):
    tp, fp, fn, tn, u1 = (counts[k] for k in ("TP", "FP", "FN", "TN", "U1"))
    fractions = {
        "precision": (tp, tp + fp, "TP + FP"),
        "recall": (tp, tp + fn, "TP + FN"),
        "f1_conditional": (2 * tp, 2 * tp + fp + fn, "2TP + FP + FN"),
        "iou_conditional": (tp, tp + fp + fn, "TP + FP + FN"),
        "f1_conservative": (2 * tp, 2 * tp + fp + fn + u1, "2TP + FP + FN + U1"),
        "iou_conservative": (tp, tp + fp + fn + u1, "TP + FP + FN + U1"),
        "accuracy_all": (tp + tn, counts["D"], "D"),
        "coverage": (counts["K"], counts["D"], "D"),
    }
    metrics, reasons = {}, {}
    for name, (numerator, denominator, formula) in fractions.items():
        metrics[name] = numerator / denominator if denominator else None
        if not denominator:
            reasons[name] = f"zero denominator: {formula}"
    return metrics, reasons


def evaluate(prediction, truth, county, *, input_masks=None):
    """Return counts, eight metrics and explicit NA reasons.

    D is always county intersect known ground truth. Prediction 2 or 255 inside
    D is unknown, never non-flood. None means no delivered output, not an array
    of unknown classifications. Input reason counts may overlap.
    """
    truth, county, domain = _domain(truth, county)
    masks = {}
    if input_masks is not None:
        for name in ("pre_valid", "post_valid", "jrc_known"):
            value = np.asarray(input_masks[name])
            if value.shape != county.shape or value.dtype != np.bool_:
                raise ValueError(f"invalid boolean input mask: {name}")
            masks[name] = value
    fingerprint = hashlib.sha256(str(domain.shape).encode() + np.packbits(domain).tobytes()).hexdigest()
    common = {
        "domain_sha256": fingerprint,
        "domain_definition": "county intersect ground-truth known; never prediction/reference mask",
        "deployment_utility": {
            "output_delivered": int(prediction is not None),
            "value": None,
            "reason": "No scalar deployment-utility formula is registered; availability is reported separately.",
        },
    }
    if prediction is None:
        return dict(common, status="NO_OUTPUT",
                    counts={"D": int(domain.sum()), **{k: None for k in ("K", "TP", "FP", "FN", "TN", "U1", "U0")}},
                    metrics={k: None for k in METRICS},
                    na_reasons={k: "no output" for k in METRICS},
                    unknown_input_reasons=None,
                    unknown_input_reason_status="no output; classification unknowns are not fabricated")
    prediction = _labels(prediction, county.shape, "prediction")
    counts, unknown = _count(prediction, truth, domain)
    metrics, reasons = _scores(counts)
    unknown_reasons = None
    if masks:
        unknown_reasons = {
            "pre_unavailable": int((unknown & ~masks["pre_valid"]).sum()),
            "post_unavailable": int((unknown & ~masks["post_valid"]).sum()),
            "jrc_unknown": int((unknown & ~masks["jrc_known"]).sum()),
            "unexplained_by_inputs": int((unknown & masks["pre_valid"] & masks["post_valid"] & masks["jrc_known"]).sum()),
        }
    return dict(common, status="REPORTED", counts=counts, metrics=metrics, na_reasons=reasons,
                unknown_input_reasons=unknown_reasons,
                unknown_input_reason_status="overlapping counts on U" if masks else "input masks not supplied")


def compare_to_reference(prediction, reference, truth, county, *, input_masks=None):
    """Compare on the same D; supplement conditional scores on common K only."""
    run = evaluate(prediction, truth, county, input_masks=input_masks)
    ref = evaluate(reference, truth, county, input_masks=input_masks)
    delta, reasons = {}, {}
    for name in METRICS:
        a, b = run["metrics"][name], ref["metrics"][name]
        delta[name] = None if a is None or b is None else a - b
        if b is None:
            reasons[name] = "reference NA: " + ref["na_reasons"][name]
        elif a is None:
            reasons[name] = "run NA: " + run["na_reasons"][name]
    if prediction is None or reference is None:
        paired = {"pixels": None, "reason": "one or both outputs missing", "run": None, "reference": None}
    else:
        truth, county, domain = _domain(truth, county)
        prediction = _labels(prediction, county.shape, "prediction")
        reference = _labels(reference, county.shape, "reference")
        common = domain & np.isin(prediction, (0, 1)) & np.isin(reference, (0, 1))
        paired = {"pixels": int(common.sum()), "domain_definition": "D intersect run K intersect reference K"}
        for name, value in (("run", prediction), ("reference", reference)):
            counts, _ = _count(value, truth, common)
            scores, na = _scores(counts)
            paired[name] = {k: scores[k] for k in CONDITIONAL}
            paired[name + "_na_reasons"] = {k: v for k, v in na.items() if k in CONDITIONAL}
    return {"run": run, "reference": ref, "delta": delta, "delta_na_reasons": reasons,
            "coverage_difference": delta["coverage"], "common_classified": paired}
