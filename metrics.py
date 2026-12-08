"""Test-set metrics on ice pixels and hallucination rate on non-ice pixels"""
import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as ssim
from datetime import datetime as dt

from SIT_and_uncertainties.config import (QUANTILES, N_QUANTILES, Q10, Q25, Q50, Q75, Q90, MASK_SCALE, ICE_MIN_NORM, EPSILON,
                              EVAL_BINS, THIN_RANGE_CM, HALLUC_THRESH_CM)


def signed_error(pred, true):
    return pred - true


def compute_quantile_coverage(y_cm, q_lo_cm, q_hi_cm):
    return float(np.mean((y_cm >= q_lo_cm) & (y_cm <= q_hi_cm)))


def compute_winkler_score(y_cm, q_lo_cm, q_hi_cm, alpha=0.20):
    width = q_hi_cm - q_lo_cm
    return float(np.mean(width + (2.0 / alpha) * (np.maximum(0, q_lo_cm - y_cm) + np.maximum(0, y_cm - q_hi_cm))))


def compute_pinball_per_quantile(y_cm, qs_cm):
    out = {}
    for i, tau in enumerate(QUANTILES):
        resid = y_cm - qs_cm[:, i]
        out[tau] = float(np.mean(np.where(resid >= 0, tau * resid, (tau - 1.0) * resid)))
    return out


def compute_interval_width_spearman(y_cm, q50_cm, q_lo_cm, q_hi_cm):
    iw = q_hi_cm - q_lo_cm
    ae = np.abs(signed_error(q50_cm, y_cm))
    r, _ = spearmanr(iw[:50_000], ae[:50_000]) if len(iw) > 100 else (np.nan, None)
    return float(r) if not np.isnan(r) else None


def compute_quantile_crossing_rate(qs_cm):
    violations = sum(np.sum(qs_cm[:, i] > qs_cm[:, i + 1]) for i in range(N_QUANTILES - 1))
    return float(violations) / (qs_cm.shape[0] * (N_QUANTILES - 1))


def compute_ece_quantile(y_cm, qs_cm, levels=(0.50, 0.80)):
    pairs = [(Q25, Q75), (Q10, Q90)]
    obs = [(nom, float(np.mean((y_cm >= qs_cm[:, lo]) & (y_cm <= qs_cm[:, hi])))) for (lo, hi), nom in zip(pairs, levels)]
    return float(np.mean([abs(o - n) for n, o in obs])), obs


def compute_discard_mf_quantile(y_cm, q50_cm, iw_cm, ns=12):
    idx = np.argsort(iw_cm)[::-1]
    ts, ms = y_cm[idx], q50_cm[idx]
    fracs = np.linspace(0, 0.85, ns)
    rmses = []
    for f in fracs:
        nd = int(f * len(ts))
        rmses.append(np.nan if len(ts) - nd < 10 else float(np.sqrt(np.mean((ts[nd:] - ms[nd:]) ** 2))))
    rmses = np.array(rmses)
    valid = ~np.isnan(rmses)
    mf_v = float(np.mean(np.diff(rmses[valid]) <= 0))
    di = float(np.nanmean(rmses[0] - rmses) / (rmses[0] + EPSILON))
    return mf_v, di, fracs.tolist(), rmses.tolist()


def compute_metrics(y_true_cm, q50_cm, iw_cm):
    """All-pixel metrics (ice + background) on q50, plus SSIM"""
    diff = signed_error(q50_cm, y_true_cm)
    all_ssim = [ssim(y_true_cm[i], q50_cm[i], channel_axis=-1, data_range=MASK_SCALE) for i in range(len(y_true_cm))]
    ice_mask = y_true_cm > (ICE_MIN_NORM * MASK_SCALE)
    mre = np.mean(np.abs(diff[ice_mask]) / (y_true_cm[ice_mask] + EPSILON)) if np.any(ice_mask) else 0.0
    return dict(MAE=float(np.mean(np.abs(diff))), RMSE=float(np.sqrt(np.mean(diff ** 2))), MRE=float(mre),
                MaxAE=float(np.max(np.abs(diff))), STD=float(np.std(diff)), Mean_SSIM=float(np.mean(all_ssim)),
                Mean_IW=float(np.mean(iw_cm))), all_ssim


def per_run_summary(masks_norm, qs_norm, chunk=64, bins=EVAL_BINS,
                    halluc_thresh_cm=HALLUC_THRESH_CM):
    """Ice-pixel test metrics for one prediction set"""
    taus = np.asarray(QUANTILES, dtype=np.float64)
    nb = len(bins) - 1
    bnames = [f"{lo:.0f}-{hi:.0f}cm" for lo, hi in zip(bins[:-1], bins[1:])]
    n = s_pin = s_abs = s_err = s_c80 = s_c50 = s_iw = s_wk = 0.0
    n_thin = s_abs_thin = 0.0
    n_b = np.zeros(nb)
    pin_b = np.zeros(nb)
    abs_b = np.zeros(nb)
    err_b = np.zeros(nb)
    c80_b = np.zeros(nb)
    n_noice = n_h = 0
    for s in range(0, len(masks_norm), chunk):
        t = np.round(np.asarray(masks_norm[s:s + chunk, ..., 0], dtype=np.float64) * MASK_SCALE, 4)
        q = np.asarray(qs_norm[s:s + chunk], dtype=np.float64) * MASK_SCALE
        ice = t > ICE_MIN_NORM * MASK_SCALE
        no_ice = ~ice
        n_noice += int(no_ice.sum())
        n_h += int((no_ice & (q[..., Q50] >= halluc_thresh_cm)).sum())
        yi, qi = t[ice], q[ice]
        if yi.size == 0:
            continue
        r = yi[:, None] - qi
        pin = np.maximum(taus * r, (taus - 1.0) * r).mean(axis=1)
        e = qi[:, Q50] - yi
        c80 = (yi >= qi[:, Q10]) & (yi <= qi[:, Q90])
        c50 = (yi >= qi[:, Q25]) & (yi <= qi[:, Q75])
        iw = qi[:, Q90] - qi[:, Q10]
        wk = iw + 10.0 * (np.maximum(0, qi[:, Q10] - yi) + np.maximum(0, yi - qi[:, Q90]))
        n += yi.size
        s_pin += pin.sum()
        s_abs += np.abs(e).sum()
        s_err += e.sum()
        s_c80 += c80.sum()
        s_c50 += c50.sum()
        s_iw += iw.sum()
        s_wk += wk.sum()
        tm = (yi >= THIN_RANGE_CM[0]) & (yi < THIN_RANGE_CM[1])
        n_thin += tm.sum()
        s_abs_thin += np.abs(e[tm]).sum()
        b = np.digitize(yi, bins) - 1
        for k in range(nb):
            m = b == k
            if m.any():
                n_b[k] += m.sum()
                pin_b[k] += pin[m].sum()
                abs_b[k] += np.abs(e[m]).sum()
                err_b[k] += e[m].sum()
                c80_b[k] += c80[m].sum()
    nan = float("nan")
    ok_b = n_b >= 50
    out = dict(pin_ice=s_pin / n if n else nan, MAE_ice=s_abs / n if n else nan, Bias_ice=s_err / n if n else nan,
               Cov80_ice=s_c80 / n if n else nan, Cov50_ice=s_c50 / n if n else nan, IW_ice=s_iw / n if n else nan,
               Winkler_ice=s_wk / n if n else nan, MAE_thin=s_abs_thin / n_thin if n_thin else nan,
               bMAE=float(np.mean(abs_b[ok_b] / n_b[ok_b])) if ok_b.any() else nan,
               bPinball=float(np.mean(pin_b[ok_b] / n_b[ok_b])) if ok_b.any() else nan,
               halluc_pct=100.0 * n_h / max(n_noice, 1))
    for k, name in enumerate(bnames):
        out[f"Pin_{name}"] = pin_b[k] / n_b[k] if ok_b[k] else nan
        out[f"MAE_{name}"] = abs_b[k] / n_b[k] if ok_b[k] else nan
        out[f"Bias_{name}"] = err_b[k] / n_b[k] if ok_b[k] else nan
        out[f"Cov80_{name}"] = c80_b[k] / n_b[k] if ok_b[k] else nan
    return {k: float(v) for k, v in out.items()}


def compute_report_all_scores(true_cm, q50_cm, qs_cm, out_dir, label="", bins=EVAL_BINS):
    """Full score report on ice pixels, for the ensemble"""
    def _scores(t, m, qs):
        err = signed_error(m, t)
        iw = qs[:, Q90] - qs[:, Q10]
        pb = compute_pinball_per_quantile(t, qs)
        ece, _ = compute_ece_quantile(t, qs)
        mf_v, di, _, _ = compute_discard_mf_quantile(t, m, iw)
        return dict(n=len(t), MAE=float(np.mean(np.abs(err))), RMSE=float(np.sqrt(np.mean(err ** 2))),
                    Bias=float(np.mean(err)), Pinball=float(np.mean(list(pb.values()))),
                    Cov80=compute_quantile_coverage(t, qs[:, Q10], qs[:, Q90]),
                    Cov50=compute_quantile_coverage(t, qs[:, Q25], qs[:, Q75]),
                    Winkler=compute_winkler_score(t, qs[:, Q10], qs[:, Q90]), MeanIW=float(iw.mean()),
                    Spearman=compute_interval_width_spearman(t, m, qs[:, Q10], qs[:, Q90]), ECE=ece,
                    CrossRate=compute_quantile_crossing_rate(qs), MF=mf_v, DI=di)

    tf_ = true_cm.flatten()
    mf = q50_cm.flatten()
    qs_f = qs_cm.reshape(-1, N_QUANTILES)
    ice = tf_ > (ICE_MIN_NORM * MASK_SCALE)
    overall = _scores(tf_[ice], mf[ice], qs_f[ice])
    per_bin = {}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ice & (tf_ >= lo) & (tf_ < hi)
        key = f"{lo:.0f}-{hi:.0f}cm"
        per_bin[key] = dict(n=int(m.sum()), note="insufficient") if m.sum() < 50 else _scores(tf_[m], mf[m], qs_f[m])

    cols = ["MAE", "RMSE", "Bias", "Pinball", "Cov80", "Cov50", "Winkler", "MeanIW", "Spearman", "ECE", "MF", "DI"]

    def _row(d):
        vals = [d.get(c) if d.get(c) is not None else float("nan") for c in cols]
        return f"| {d.get('n', '')} | " + " | ".join(f"{v:.2f}" for v in vals) + " |"

    header = "| n | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n"
    lines = [f"# Scores -- {label}\n", f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
             "## All ice pixels\n", header, _row(overall), "\n## Per thickness bin\n", "| bin " + header]
    for bname, d in per_bin.items():
        lines.append(f"| {bname}: n={d['n']}, {d['note']} |" if "note" in d else f"| {bname} " + _row(d))
    path = out_dir / f"report_scores_{label}_{dt.now().strftime('%Y%m%d_%H%M%S')}.md"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Scores saved: {path}")
    return dict(overall=overall, per_bin=per_bin)


def diagnose_quantiles_per_bin(true_cm, qs_cm, label="", bins=EVAL_BINS, diag_path=None):
    tf_ = true_cm.flatten()
    qs_f = qs_cm.reshape(-1, N_QUANTILES) * MASK_SCALE
    lines = [f"# Quantile diagnostics [{label}]\n"]
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (tf_ >= lo) & (tf_ < hi)
        n = m.sum()
        if n == 0:
            continue
        t = tf_[m]
        qs = qs_f[m]
        iw = qs[:, Q90] - qs[:, Q10]
        ae = np.abs(signed_error(qs[:, Q50], t))
        r_sp = compute_interval_width_spearman(t, qs[:, Q50], qs[:, Q10], qs[:, Q90])
        lines.append(f"- {lo:.0f}-{hi:.0f}cm | n={n:,} | medMAE={ae.mean():.2f}cm | IW={iw.mean():.2f} +- {iw.std():.2f}cm | "
                     f"cov80={compute_quantile_coverage(t, qs[:, Q10], qs[:, Q90]):.2f} | "
                     f"cov50={compute_quantile_coverage(t, qs[:, Q25], qs[:, Q75]):.2f} | "
                     f"Spearman(IW,|e|)={r_sp if r_sp is not None else float('nan'):+.2f}")
    report = "\n".join(lines)
    print(report)
    if diag_path:
        with open(diag_path, "a") as f:
            f.write(f"\n[{dt.now().strftime('%Y-%m-%d %H:%M:%S')}]\n{report}\n")


def compute_discard_curve(t, m, iw, ns=12):
    idx = np.argsort(iw)[::-1]
    ts = t[idx]
    ms = m[idx]
    fracs = np.linspace(0, 0.85, ns)
    rmses = []
    for f in fracs:
        nd = int(f * len(ts))
        rmses.append(np.nan if len(ts) - nd < 10 else float(np.sqrt(np.mean((ts[nd:] - ms[nd:])**2))))
    return fracs.tolist(), rmses


def compute_ece_per_bin(true_cm, qs_norm, bins=EVAL_BINS, ice_min_norm=ICE_MIN_NORM):
    tf_ = true_cm.flatten()
    qs_f = qs_norm.reshape(-1, N_QUANTILES) * MASK_SCALE
    ice = tf_ > ice_min_norm * MASK_SCALE
    result = {"overall": compute_ece_quantile(tf_[ice], qs_f[ice])[0]}
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ice & (tf_ >= lo) & (tf_ < hi)
        result[f"{lo:.0f}-{hi:.0f}cm"] = None if m.sum() < 50 else compute_ece_quantile(tf_[m], qs_f[m])[0]
    return result
