"""Loss ablation configs A0-F and G (GPL loss), and per-value inverse-frequency weight table"""
import json
import hashlib
import numpy as np
import tensorflow as tf
from pathlib import Path

from SIT_and_uncertainties.config import QUANTILES, ICE_MIN_NORM, MASK_SCALE, EPSILON, SMOOTHING

# Loss configurations: flags only
LOSS_CONFIGS = {
    "A0": dict(use_weights=False, use_boost=False, use_under=False, use_bg=False),
    "A": dict(use_weights=False, use_boost=False, use_under=False, use_bg=True),
    "B": dict(use_weights=True,  use_boost=False, use_under=False, use_bg=True),
    "C": dict(use_weights=True,  use_boost=True,  use_under=False, use_bg=True),
    "D": dict(use_weights=True,  use_boost=False, use_under=True,  use_bg=True),
    "E": dict(use_weights=True,  use_boost=True,  use_under=True,  use_bg=True),
    "F": dict(use_weights=False, use_boost=True,  use_under=True,  use_bg=True),
    "G": dict(gpl=True, use_bg=True),
}


#per-value inverse frequency weights (training split only)
def _dataset_fingerprint(tfrecord_path):
    p = Path(tfrecord_path)
    stat = p.stat()
    return hashlib.md5(f"{p.name}_{stat.st_size}_{int(stat.st_mtime)}".encode()).hexdigest()[:12]


def compute_pixel_counts_from_masks(masks_np, mask_scale=MASK_SCALE, max_value=61):
    counts = np.zeros(max_value + 1, dtype=np.int64)
    for s in range(0, len(masks_np), 256):   # chunked: bounded RAM
        v = np.clip(np.round(np.asarray(masks_np[s:s + 256]).ravel() * mask_scale), 0, max_value).astype(np.int64)
        counts += np.bincount(v, minlength=max_value + 1)
    return {v: int(counts[v]) for v in range(max_value + 1)}


def get_or_compute_pixel_counts(train_masks_np, train_tfrecord_path, cache_dir, tag="train_only"):
    cache_path = Path(cache_dir) / f"pixel_counts_{_dataset_fingerprint(train_tfrecord_path)}_{tag}.json"
    if cache_path.exists():
        print(f"Loading cached pixel counts: {cache_path}")
        with open(cache_path) as f:
            return {int(k): v for k, v in json.load(f).items()}
    print(f"Computing pixel counts from {len(train_masks_np)} training images...")
    counts = compute_pixel_counts_from_masks(train_masks_np)
    with open(cache_path, "w") as f:
        json.dump(counts, f, indent=2)
    return counts


def build_per_value_weight_table(pixel_counts, smoothing=SMOOTHING):
    counts = np.array([pixel_counts.get(v, 100) for v in range(62)], dtype=np.float32)
    median_count = float(np.median(counts[2:]))
    inv_freq = 1.0 / (counts + smoothing * median_count)
    inv_freq[0] = 0.0
    inv_freq[1] = 0.0
    inv_freq = inv_freq / (float(np.mean(inv_freq[2:])) + 1e-10)
    print("Per-value weight table (selected values):")
    for v in [2, 5, 11, 15, 21, 30, 31, 36, 45, 52, 56, 57, 61]:
        print(f"  y={v:2d}cm: count={pixel_counts.get(v,0):>12,}  weight={inv_freq[v]:.4f}")
    return tf.constant(inv_freq, dtype=tf.float32)


#configs A0 to F
def make_quantile_loss(use_weights, use_boost, use_under, use_bg, background_penalty, thick_boost, ratio_factor,
                       weight_table=None, quantiles=QUANTILES,
                       ice_min_norm=ICE_MIN_NORM, mask_scale=MASK_SCALE, epsilon=EPSILON):
    taus = tf.reshape(tf.constant(quantiles, dtype=tf.float32), [1, 1, 1, -1])
    _nq = len(quantiles)
    _q50 = len(quantiles) // 2
    _ms, _eps, _ice = float(mask_scale), float(epsilon), float(ice_min_norm)
    _bg, _tb, _rf = float(background_penalty), float(thick_boost), float(ratio_factor)
    if use_weights and weight_table is None:
        raise ValueError("per-value weights requested but weight_table is None")

    def loss_fn(y_true, y_pred):
        ice_mask = tf.cast(y_true > _ice, tf.float32)  # (B,H,W,1)
        y_cm = y_true * _ms
        pred_cm = y_pred * _ms  #(B,H,W,Q)

        #pixel weights, normalised to sum 1 over ice pixels of the batch
        if use_weights:
            y_cm_int = tf.clip_by_value(tf.cast(tf.round(y_cm[..., 0]), tf.int32), 0, 61)
            w = tf.gather(weight_table, y_cm_int)[..., tf.newaxis] * ice_mask
        else:
            w = ice_mask
        w = w / tf.maximum(tf.reduce_sum(w), _eps)

        if use_boost or use_under:
            t_ramp = (tf.clip_by_value((y_cm - 15.0) / 15.0, 0.0, 1.0)
                      + 0.75 * tf.clip_by_value((y_cm - 30.0) / 31.0, 0.0, 1.0))

        #pinball, summed over quantiles
        resid = y_cm - pred_cm   #(B,H,W,Q)
        pinball_sum = tf.reduce_sum(tf.maximum(taus * resid, (taus - 1.0) * resid), axis=-1, keepdims=True)
        if use_boost:
            pinball_sum = pinball_sum * (1.0 + (_tb - 1.0) * t_ramp)
        total = tf.reduce_sum(w * pinball_sum)

        #one-sided thick-ice underprediction of q50
        if use_under:
            under_cm = tf.nn.relu(y_cm - pred_cm[..., _q50:_q50 + 1])
            thick_weight = w * t_ramp
            n_thick_eff = tf.maximum(tf.reduce_sum(thick_weight), _eps)
            total = total + _rf * tf.reduce_sum(thick_weight * under_cm) / n_thick_eff

        #background suppression (all non-ice pixels, all quantiles)
        if use_bg:
            bg_mask = 1.0 - ice_mask
            n_bg = tf.maximum(tf.reduce_sum(bg_mask), 1.0)
            total = total + _bg * tf.reduce_sum(bg_mask * tf.abs(pred_cm)) / (n_bg * _nq)
        return total

    loss_fn.__name__ = "quantile_pinball_loss"
    return loss_fn


def build_gpl_tables(pixel_counts, thick_boost, beta, w_floor, w_cap, smoothing=SMOOTHING, z_max=82):
    """Threshold weights w(z) on integer cm 0..z_max-1: tempered inverse frequency x thick-ice ramp, clipped to
    [w_floor, w_cap] (strictly positive), and their cumulative integral V"""
    counts = np.array([pixel_counts.get(v, 0) for v in range(62)], dtype=np.float64)
    smoothed = counts + smoothing * np.median(counts[2:])
    w = smoothed ** (-beta)
    w = w / w[2:].mean() # mean weight over ice values = 1
    w = np.concatenate([w, np.full(z_max - 62, w[61])])  #extend to prediction range (81 cm)
    z = np.arange(z_max, dtype=np.float64)
    ramp = np.clip((z - 15.0) / 15.0, 0, 1) + 0.75 * np.clip((z - 30.0) / 31.0, 0, 1)
    w = np.clip(w * (1.0 + (thick_boost - 1.0) * ramp), w_floor, w_cap)
    V = np.concatenate([[0.0], np.cumsum(w)])
    print(f"GPL threshold weights (beta={beta}, thick_boost={thick_boost}, floor={w_floor}, cap={w_cap}):")
    for v in [0, 1, 2, 5, 10, 15, 20, 30, 40, 50, 61]:
        print(f"  z={v:2d}cm: count={int(counts[v]) if v < 62 else 0:>12,}  w={w[v]:.4f}")
    return tf.constant(w, tf.float32), tf.constant(V, tf.float32)


def make_gpl_quantile_loss(w_tab, V_tab, background_penalty, use_bg=True,
                           quantiles=QUANTILES, ice_min_norm=ICE_MIN_NORM, mask_scale=MASK_SCALE):
    """GPL quantile loss: pinball on v(y) - v(q) similar to other configs"""
    taus = tf.reshape(tf.constant(quantiles, tf.float32), [1, 1, 1, -1])
    _nq, _ms, _ice, _bg = len(quantiles), float(mask_scale), float(ice_min_norm), float(background_penalty)
    zmax = float(w_tab.shape[0] - 1)  #81 cm
    w_last = w_tab[-1]

    def v(z):
        zc = tf.clip_by_value(z, 0.0, zmax)
        k = tf.minimum(tf.floor(zc), zmax - 1.0)
        i = tf.cast(k, tf.int32)
        base = tf.gather(V_tab, i) + tf.gather(w_tab, i) * (zc - k)
        return base + w_last * tf.maximum(z - zmax, 0.0)  #linear beyond 81 cm; gradient never vanishes

    def loss_fn(y_true, y_pred):
        ice_mask = tf.cast(y_true > _ice, tf.float32)
        y_cm, pred_cm = y_true * _ms, y_pred * _ms
        r = v(y_cm) - v(pred_cm)  #(B,H,W,Q)
        pin = tf.reduce_sum(tf.maximum(taus * r, (taus - 1.0) * r), axis=-1, keepdims=True)
        total = tf.reduce_sum(ice_mask * pin) / tf.maximum(tf.reduce_sum(ice_mask), 1.0)
        if use_bg:
            bg_mask = 1.0 - ice_mask
            n_bg = tf.maximum(tf.reduce_sum(bg_mask), 1.0)
            total = total + _bg * tf.reduce_sum(bg_mask * tf.abs(pred_cm)) / (n_bg * _nq)
        return total

    loss_fn.__name__ = "quantile_pinball_loss"
    return loss_fn
