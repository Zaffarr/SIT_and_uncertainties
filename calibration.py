"""Conformalized quantile regression (Mondrian, grouped by predicted q50) and comparison with ice-chart bounds"""
import numpy as np
from datetime import datetime as dt

from SIT_and_uncertainties.config import Q10, Q50, Q90, MASK_SCALE, TCU_SCALE, ICE_MIN_NORM, EPSILON, EVAL_BINS, CQR_ALPHA


def compute_cqr_adjustment_per_bin(ens_qs_norm_cal, cal_masks, bins=EVAL_BINS,
                                   ice_min_norm=ICE_MIN_NORM, alpha=CQR_ALPHA):
    """conformity scores of calibration ice pixels grouped by the bin of predicted q50.
    Returns q_hats {bin_key: q_hat_norm} and per-pixel scores of all calibration ice pixels"""
    y_norm = np.asarray(cal_masks).flatten()
    q50_cm = ens_qs_norm_cal[..., Q50].flatten() * MASK_SCALE
    q10 = ens_qs_norm_cal[..., Q10].flatten()
    q90 = ens_qs_norm_cal[..., Q90].flatten()
    scores_all = np.maximum(q10 - y_norm, y_norm - q90)
    ice = y_norm > ice_min_norm
    scores = scores_all[ice]
    n_ice = len(scores)
    level = min(np.ceil((n_ice + 1) * (1.0 - alpha)) / n_ice, 1.0)
    print(f"\n  CQR global (diagnostic): q_hat={float(np.quantile(scores, level))*MASK_SCALE:.2f}cm  n_ice={n_ice:,}")
    q_hats = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ice & (q50_cm >= lo) & (q50_cm < hi)
        key = f"{lo:.0f}-{hi:.0f}"
        n = int(m.sum())
        if n < 100:
            q_hats[key] = 0.0
            continue
        lev = min(np.ceil((n + 1) * (1.0 - alpha)) / n, 1.0)
        q_hats[key] = float(np.quantile(scores_all[m], lev))
        print(f"  Bin {key}cm (by predicted q50): n={n:,}  q_hat={q_hats[key]*MASK_SCALE:.2f}cm")
    return q_hats, scores


def apply_cqr_per_bin(qs_norm, q_hats, bins=EVAL_BINS):
    """Applies the per-bin adjustment, routing every pixel by its predicted q50"""
    qs_adj = qs_norm.copy()
    q50 = qs_norm[..., Q50] * MASK_SCALE
    for (lo, hi) in zip(bins[:-1], bins[1:]):
        q_hat = q_hats.get(f"{lo:.0f}-{hi:.0f}", 0.0)
        mask = (q50 >= lo) & (q50 < hi)
        qs_adj[..., Q10][mask] = np.maximum(0.0, qs_norm[..., Q10][mask] - q_hat)
        qs_adj[..., Q90][mask] = np.minimum(TCU_SCALE / MASK_SCALE, qs_norm[..., Q90][mask] + q_hat)
    return qs_adj


def validate_intervals_with_bounds(qs_adj_norm, true_masks, lower_cm, upper_cm, ice_min_norm=ICE_MIN_NORM,
                                   out_dir=None, label=""):
    """Independent validation of calibrated intervals against the ice-chart bounds"""
    ice = (np.asarray(true_masks).flatten() > ice_min_norm)
    y_cm = np.asarray(true_masks).flatten()[ice] * MASK_SCALE
    q10_cm = qs_adj_norm[..., Q10].flatten()[ice] * MASK_SCALE
    q90_cm = qs_adj_norm[..., Q90].flatten()[ice] * MASK_SCALE
    lo_cm = np.asarray(lower_cm).flatten()[ice]
    up_cm = np.asarray(upper_cm).flatten()[ice]
    ov_lo = np.maximum(q10_cm, lo_cm)
    ov_hi = np.minimum(q90_cm, up_cm)
    has_overlap = ov_hi > ov_lo
    ov_len = np.maximum(0.0, ov_hi - ov_lo)
    un_len = np.maximum(q90_cm, up_cm) - np.minimum(q10_cm, lo_cm) + EPSILON
    left, right = (q10_cm <= lo_cm), (q90_cm >= up_cm)
    res = dict(overlap_rate=float(np.mean(has_overlap)), iou_mean=float(np.mean(ov_len / un_len)),
               model_contains_bounds=float(np.mean(left & right)),
               bounds_contain_model=float(np.mean((lo_cm <= q10_cm) & (up_cm >= q90_cm))),
               model_covers_only_lower=float(np.mean(left & ~right)), model_covers_only_upper=float(np.mean(right & ~left)))
    per_bin = {}
    for lo_b, hi_b in zip(EVAL_BINS[:-1], EVAL_BINS[1:]):
        m = (y_cm >= lo_b) & (y_cm < hi_b)
        key = f"{lo_b:.0f}-{hi_b:.0f}cm"
        per_bin[key] = None if m.sum() < 50 else dict(overlap_rate=float(np.mean(has_overlap[m])),
                                                      iou_mean=float(np.mean((ov_len / un_len)[m])), n=int(m.sum()))
    lines = [f"# Model interval vs bounds validation [{label}]", f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}", "",
             f"## All ice pixels (n={ice.sum():,})"] + [f"  {k}: {v:.4f}" for k, v in res.items()] + ["", "## Per bin"]
    for bname, d in per_bin.items():
        lines.append(f" {bname}: insufficient data" if d is None else
                     f" {bname}: overlap={d['overlap_rate']:.4f}  IoU={d['iou_mean']:.4f}  n={d['n']:,}")
    report = "\n".join(lines)
    print(report)
    if out_dir is not None:
        with open(out_dir / f"bounds_validation_{label}.md", "w") as f:
            f.write(report + "\n")
    res["per_bin"] = per_bin
    return res

