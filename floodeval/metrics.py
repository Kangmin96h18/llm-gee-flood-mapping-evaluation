"""Map-agreement metrics with explicit unknown handling (protocol v1.3, Section 3.2).

Inputs are integer arrays on the same grid using the project encoding:
0 = classified negative (dry / non-water), 1 = classified positive,
2 = unknown inside the evaluation area, 255 = outside / NoData.

Pixels where the reference is not 0/1 are outside the comparison domain; they
are counted separately (``reference_unknown_*``) and never turned into dry land.
"""

from __future__ import annotations

from typing import Any

import numpy as np

NEG, POS, UNKNOWN, OUTSIDE = 0, 1, 2, 255


def _ratio(numerator: int, denominator: int, name: str, reasons: dict[str, str]) -> float | None:
    if denominator == 0:
        reasons[name] = "zero denominator"
        return None
    return numerator / denominator


def confusion(pred: np.ndarray, ref: np.ndarray, domain: np.ndarray | None = None) -> dict[str, int]:
    pred, ref = np.asarray(pred), np.asarray(ref)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: prediction {pred.shape} vs reference {ref.shape}")
    allowed = {NEG, POS, UNKNOWN, OUTSIDE}
    for name, arr in (("prediction", pred), ("reference", ref)):
        bad = set(np.unique(arr).tolist()) - allowed
        if bad:
            raise ValueError(f"{name} contains values outside {{0,1,2,255}}: {sorted(bad)[:10]}")
    inside = np.ones(pred.shape, bool) if domain is None else np.asarray(domain, bool)
    ref_known = inside & ((ref == NEG) | (ref == POS))
    p_pos, p_neg = pred == POS, pred == NEG
    p_unknown = ~(p_pos | p_neg)  # 2 or 255 inside the reference domain = no prediction
    r_pos, r_neg = ref_known & (ref == POS), ref_known & (ref == NEG)
    ref_unknown = inside & ~ref_known & (ref != OUTSIDE)
    return {
        "TP": int((p_pos & r_pos).sum()),
        "FP": int((p_pos & r_neg).sum()),
        "FN": int((p_neg & r_pos).sum()),
        "TN": int((p_neg & r_neg).sum()),
        "U1": int((p_unknown & r_pos).sum()),
        "U0": int((p_unknown & r_neg).sum()),
        "reference_unknown_pred_pos": int((ref_unknown & p_pos).sum()),
        "reference_unknown_pred_neg": int((ref_unknown & p_neg).sum()),
        "reference_unknown_pred_unknown": int((ref_unknown & p_unknown).sum()),
    }


def scores(counts: dict[str, int]) -> dict[str, Any]:
    tp, fp, fn, tn, u1, u0 = (counts[k] for k in ("TP", "FP", "FN", "TN", "U1", "U0"))
    reasons: dict[str, str] = {}
    classified = tp + fp + fn + tn
    out: dict[str, Any] = {
        "classified_coverage": _ratio(classified, classified + u1 + u0, "classified_coverage", reasons),
        "precision": _ratio(tp, tp + fp, "precision", reasons),
        "recall": _ratio(tp, tp + fn, "recall", reasons),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn, "f1", reasons),
        "iou": _ratio(tp, tp + fp + fn, "iou", reasons),
        "scores_conditional_on_classified": bool(u1 or u0),
    }
    if u1 or u0:
        out["full_domain_recall"] = _ratio(tp, tp + fn + u1, "full_domain_recall", reasons)
        out["coverage_aware_f1"] = _ratio(2 * tp, 2 * tp + fp + fn + u1, "coverage_aware_f1", reasons)
        out["coverage_aware_iou"] = _ratio(tp, tp + fp + fn + u1, "coverage_aware_iou", reasons)
    out["undefined"] = reasons
    return out


def compare(pred: np.ndarray, ref: np.ndarray, domain: np.ndarray | None = None) -> dict[str, Any]:
    counts = confusion(pred, ref, domain)
    return {"counts": counts, **scores(counts)}


def unknown_agreement(pred: np.ndarray, ref: np.ndarray) -> dict[str, int]:
    """For comparison with the reference implementation: do unknown masks match?"""
    pred, ref = np.asarray(pred), np.asarray(ref)
    inside = (ref != OUTSIDE) | (pred != OUTSIDE)
    pu, ru = (pred == UNKNOWN) & inside, (ref == UNKNOWN) & inside
    return {
        "both_unknown": int((pu & ru).sum()),
        "pred_unknown_only": int((pu & ~ru).sum()),
        "ref_unknown_only": int((ru & ~pu).sum()),
        "outside_mismatch": int(((pred == OUTSIDE) != (ref == OUTSIDE)).sum()),
    }
