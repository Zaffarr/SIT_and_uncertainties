"""Seasonal, hallucination, HIGHTSI-baseline, channel-ablation, source-reliability and distance-to-edge analyses."""
import gc
import time
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import backend
from scipy.stats import spearmanr
from scipy.ndimage import distance_transform_edt
from datetime import datetime as dt

from SIT_and_uncertainties.config import (IMG_FULL, N_CHANNELS, N_QUANTILES, Q10, Q25, Q50, Q75, Q90, MASK_SCALE, ICE_MIN_NORM,
                              EVAL_BINS, HALLUC_THRESH_CM, S1_SCALE, AMSR2_SCALE, HIGHTSI_SCALE)
from SIT_and_uncertainties.metrics import (signed_error, compute_quantile_coverage, compute_pinball_per_quantile,
                               compute_ece_quantile, compute_interval_width_spearman, compute_metrics,
                               compute_report_all_scores)
from SIT_and_uncertainties.models import build_model, predict_dataset
from SIT_and_uncertainties.plots import _plot_hallucination_group


def compute_seasonal_metrics(true_cm, ens_q50_cm, ens_qs_cm, season_idx, month_idx,
                             out_dir, label="", ens_qs_cm_cal=None):
    ice_thresh = ICE_MIN_NORM * MASK_SCALE

    def _season_scores(indices, name, qs_cm_override=None):
        if len(indices) == 0:
            return None
        qs_use = qs_cm_override if qs_cm_override is not None else ens_qs_cm
        t_s = true_cm[indices].flatten()
        m_s = ens_q50_cm[indices].flatten()
        qs_s = qs_use[indices].reshape(-1, N_QUANTILES)
        ice = t_s > ice_thresh
        if ice.sum() < 100:
            return None
        t_i = t_s[ice]
        m_i = m_s[ice]
        qs_i = qs_s[ice]
        err = signed_error(m_i, t_i)
        iw = qs_i[:, Q90] - qs_i[:, Q10]
        pb = compute_pinball_per_quantile(t_i, qs_i)
        ece, _ = compute_ece_quantile(t_i, qs_i)
        r_sp = compute_interval_width_spearman(t_i, m_i, qs_i[:, Q10], qs_i[:, Q90])
        cov80 = compute_quantile_coverage(t_i, qs_i[:, Q10], qs_i[:, Q90])
        cov50 = compute_quantile_coverage(t_i, qs_i[:, Q25], qs_i[:, Q75])
        per_bin = {}
        for lo, hi in zip(EVAL_BINS[:-1], EVAL_BINS[1:]):
            bm = (t_i >= lo) & (t_i < hi)
            if bm.sum() < 50:
                continue
            bkey = f"{lo:.0f}-{hi:.0f}cm"
            per_bin[bkey] = dict(
                n = int(bm.sum()),
                MAE = float(np.mean(np.abs(err[bm]))),
                Bias = float(np.mean(err[bm])),
                RMSE = float(np.sqrt(np.mean(err[bm]**2))),
                Cov80 = compute_quantile_coverage(t_i[bm], qs_i[bm, Q10], qs_i[bm, Q90]),
                MeanIW = float(np.mean(iw[bm])),
            )
        return dict(name = name, n_imgs = len(indices), n_px = int(ice.sum()),
                    MAE = float(np.mean(np.abs(err))), RMSE = float(np.sqrt(np.mean(err**2))),
                    Bias = float(np.mean(err)), Pinball = float(np.mean(list(pb.values()))),
                    Cov80 = cov80, Cov50 = cov50, MeanIW = float(np.mean(iw)), ECE = ece,
                    Spearman = r_sp if r_sp is not None else float("nan"), per_bin = per_bin)

    season_scores = {} #raw scores
    for sname, sidx in season_idx.items():
        s = _season_scores(sidx, sname)
        if s:
            season_scores[sname] = s

    month_scores = {}
    for mname, midx in month_idx.items():
        s = _season_scores(midx, mname)
        if s:
            month_scores[mname] = s

    season_scores_cal = {} #calibrated scores
    month_scores_cal = {}
    if ens_qs_cm_cal is not None:
        for sname, sidx in season_idx.items():
            s = _season_scores(sidx, sname, qs_cm_override=ens_qs_cm_cal)
            if s:
                season_scores_cal[sname] = s
        for mname, midx in month_idx.items():
            s = _season_scores(midx, mname, qs_cm_override=ens_qs_cm_cal)
            if s:
                month_scores_cal[mname] = s

    #to get a value from calibrated dict
    def _cal(d, key):
        v = d.get(key, float("nan"))
        if v is None:
            return float("nan")
        return v

    def _fmt(v, plus=False):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "N/A"
        return f"{v:+.2f}" if plus else f"{v:.2f}"

    # per-season summary
    season_header = (
        "| Season | N_imgs | MAE | RMSE | Bias | "
        "Cov80 | Cov80_CQR | MeanIW | MeanIW_CQR | "
        "ECE | ECE_CQR | Spearman | Spearman_CQR |")
    season_sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"

    season_rows = []
    for sname, s in season_scores.items():
        sc = season_scores_cal.get(sname, {})
        season_rows.append(
            f"{sname} | {s['n_imgs']} "
            f"{_fmt(s['MAE'])} "
            f"{_fmt(s['RMSE'])} "
            f"{_fmt(s['Bias'], plus=True)} "
            f"{_fmt(s['Cov80'])} "
            f"{_fmt(_cal(sc, 'Cov80'))} "
            f"{_fmt(s['MeanIW'])} "
            f"{_fmt(_cal(sc, 'MeanIW'))} "
            f"{_fmt(s['ECE'])} "
            f"{_fmt(_cal(sc, 'ECE'))} "
            f"{_fmt(s['Spearman'], plus=True)} "
            f"{_fmt(_cal(sc, 'Spearman'), plus=True)} |")

    # per-month summary
    month_header = (
        "| Month | N_imgs | MAE | RMSE | Bias | "
        "Cov80 | Cov80_CQR | MeanIW | MeanIW_CQR | "
        "ECE | ECE_CQR | Spearman | Spearman_CQR |")
    month_sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|"

    month_order = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    month_rows = []
    for mname in month_order:
        if mname not in month_scores:
            continue
        s = month_scores[mname]
        sc = month_scores_cal.get(mname, {})
        month_rows.append(
            f"{mname} | {s['n_imgs']} "
            f"{_fmt(s['MAE'])} "
            f"{_fmt(s['RMSE'])} "
            f"{_fmt(s['Bias'], plus=True)} "
            f"{_fmt(s['Cov80'])} "
            f"{_fmt(_cal(sc, 'Cov80'))} "
            f"{_fmt(s['MeanIW'])} "
            f"{_fmt(_cal(sc, 'MeanIW'))} "
            f"{_fmt(s['ECE'])} "
            f"{_fmt(_cal(sc, 'ECE'))} "
            f"{_fmt(s['Spearman'], plus=True)} "
            f"{_fmt(_cal(sc, 'Spearman'), plus=True)} |")

    #Per-season per-bin bias
    bin_header = "| Season | 2-5cm | 5-15cm | 15-30cm | 30-61cm |"
    bin_sep = "|---|---|---|---|---|"
    bin_rows = []
    for sname, s in season_scores.items():
        pb = s["per_bin"]
        vals = [pb.get(b, {}).get("Bias", float("nan")) for b in ["2-5cm", "5-15cm", "15-30cm", "30-61cm"]]
        bin_rows.append(
            f"{sname} | " +
            " ".join(_fmt(v, plus=True) for v in vals) + " |")

    lines = [
        f"# Seasonal Evaluation Report [{label}]",
        f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"## Per-Season Summary",
        f"",
        season_header,
        season_sep,
        *season_rows,
        f"",
        f"## Per-Month Summary",
        f"",
        month_header,
        month_sep,
        *month_rows,
        f"",
        f"## Per-Season, Per-Bin Bias",
        f"",
        bin_header,
        bin_sep,
        *bin_rows,
    ]

    report = "\n".join(lines)
    path = out_dir / f"seasonal_metrics_{label}.md"
    with open(path, "w") as f:
        f.write(report + "\n")
    print(f"\n  Seasonal metrics saved: {path}")
    print(report)

    return season_scores, month_scores, season_scores_cal, month_scores_cal


def benchmark_inference_cost(model, input_shape=(IMG_FULL[0], IMG_FULL[1], N_CHANNELS),
                             n_warmup=5, n_timed=30, batch_size=16):
    dummy = np.random.randn(batch_size, *input_shape).astype(np.float32)
    for _ in range(n_warmup):
        model(dummy, training=False)
    t0 = time.perf_counter()
    for _ in range(n_timed):
        model(dummy, training=False).numpy()
    ms_per_batch = (time.perf_counter() - t0) / n_timed * 1000
    peak_mem_mb = None
    if tf.config.list_physical_devices("GPU"):
        try:
            peak_mem_mb = tf.config.experimental.get_memory_info("GPU:0")["peak"] / (1024**2)
        except Exception:
            pass
    return dict(n_params=int(model.count_params()), ms_per_batch=float(ms_per_batch),
                ms_per_image=float(ms_per_batch / batch_size), peak_mem_mb=peak_mem_mb)


def ensemble_size_sensitivity(all_run_q50, Ns=(2, 3, 5)):
    out = {}
    for n in Ns:
        if n > all_run_q50.shape[0]:
            continue
        epi = np.std(all_run_q50[:n], axis=0) * MASK_SCALE
        out[n] = dict(mean_epistemic_std_cm=float(epi.mean()), std_epistemic_std_cm=float(epi.std()))
    return out


def analyse_ice_hallucination(true_cm, ens_q50_cm, test_imgs, out_dir, label="", plot_q50_cm=None,
                              hallucination_thresh_cm=HALLUC_THRESH_CM, n_groups=10, n_per_group=5, make_plots=True):
    """Hallucination: q50 >= hallucination_thresh_cm on non-ice pixels. Rates use ens_q50_cm; the example figures
    show plot_q50_cm"""
    if plot_q50_cm is None:
        plot_q50_cm = ens_q50_cm
    ice_thresh = ICE_MIN_NORM * MASK_SCALE
    n_imgs = true_cm.shape[0]
    t_flat = true_cm.flatten()
    m_flat = ens_q50_cm.flatten()
    no_ice = t_flat <= ice_thresh
    halluc_mask = no_ice & (m_flat >= hallucination_thresh_cm)
    halluc_rate = float(halluc_mask.sum()) / float(no_ice.sum()) if no_ice.sum() > 0 else 0.0
    halluc_mean_pred = float(np.mean(m_flat[halluc_mask])) if halluc_mask.sum() > 0 else 0.0
    print(f"\n  Ice Hallucination [{label}]: {halluc_mask.sum():,} of {no_ice.sum():,} no-ice pixels "
          f"({halluc_rate*100:.3f}%), mean predicted thickness {halluc_mean_pred:.2f}cm")
    with open(out_dir / f"hallucination_{label}.md", "w") as f:
        f.write(f"# Ice Hallucination [{label}]\n\nDefinition: q50 >= {hallucination_thresh_cm} cm on no-ice pixels "
                f"(land and open water)\n\n| Metric | Value |\n|---|---|\n"
                f" No-ice pixels | {no_ice.sum():,} |\n| Hallucinated pixels | {halluc_mask.sum():,} |\n"
                f" Hallucination rate | {halluc_rate*100:.2f}% |\n"
                f" Mean predicted thickness (hallucinated px) | {halluc_mean_pred:.2f}cm |\n")
    per_image_rate = np.zeros(n_imgs, dtype=np.float32)
    per_image_n = np.zeros(n_imgs, dtype=np.int32)
    for i in range(n_imgs):
        ni = true_cm[i, :, :, 0] <= ice_thresh
        h_i = ni & (ens_q50_cm[i] >= hallucination_thresh_cm)
        per_image_n[i] = int(h_i.sum())
        per_image_rate[i] = float(h_i.sum()) / float(ni.sum()) if ni.sum() > 0 else 0.0
    worst_idx = np.argsort(per_image_rate)[::-1][:n_groups * n_per_group]
    for g in range(n_groups if make_plots else 0):
        idxs = worst_idx[g * n_per_group:(g + 1) * n_per_group]
        if len(idxs):
            _plot_hallucination_group(true_cm, plot_q50_cm, test_imgs, idxs, per_image_rate, per_image_n, ice_thresh,
                                      hallucination_thresh_cm, out_dir, label=f"{label}_set{g+1:02d}")
    return dict(halluc_rate_pct=float(halluc_rate * 100), halluc_n_pixels=int(halluc_mask.sum()),
                halluc_mean_pred_cm=halluc_mean_pred, per_image_rate_mean=float(per_image_rate.mean() * 100),
                per_image_rate_max=float(per_image_rate.max() * 100))


def compute_hightsi_baseline(test_imgs, test_masks, out_dir, label=""):
    """HIGHTSI (channel 9) as a physics-only baseline, scored with the same metrics"""
    hightsi_cm = np.asarray(test_imgs[..., 9:10], dtype=np.float32) * HIGHTSI_SCALE
    true_cm = np.asarray(test_masks, dtype=np.float32) * MASK_SCALE
    metrics, _ = compute_metrics(true_cm, hightsi_cm, np.zeros_like(hightsi_cm[..., 0]))
    qs_fake_cm = np.repeat(hightsi_cm, N_QUANTILES, axis=-1)
    scores = compute_report_all_scores(true_cm, hightsi_cm[..., 0], qs_fake_cm, out_dir, label=f"hightsi_baseline_{label}")
    lines = [f"# HIGHTSI Physics Baseline [{label}]", "", "## Top-level metrics (all pixels)", "| Metric | HIGHTSI |",
             "|---|---|"] + [f"| {k} | {v:.4f} |" for k, v in metrics.items()] + \
            ["", "## Per-bin (ice pixels)", "| Bin | MAE | Bias | RMSE |", "|---|---|---|---|"]
    for bname, d in scores["per_bin"].items():
        if "note" not in d:
            lines.append(f"| {bname} | {d['MAE']:.3f} | {d['Bias']:+.3f} | {d['RMSE']:.3f} |")
    with open(out_dir / f"hightsi_baseline_{label}.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    ice_metrics = dict(MAE_ice=scores["overall"]["MAE"], Bias_ice=scores["overall"]["Bias"],
                       MAE_thick=scores["per_bin"].get("30-61cm", {}).get("MAE", float("nan")))
    return metrics, scores, ice_metrics


def analyse_input_signal_vs_thickness(test_imgs, true_cm, out_dir, label=""):
    """Plots mean and std of each input channel against true ice thickness bins.
    Flat curves above 30cm indicate possible sensor saturation / loss of discriminability"""
    ice_thresh = ICE_MIN_NORM * MASK_SCALE
    channel_names = ["SAR HH", "SAR HV", "SAR HH/HV CC",
        "AMSR2 6V", "AMSR2 10V", "AMSR2 18V", "AMSR2 23V", "AMSR2 36V", "AMSR2 89V",
        "HIGHTSI"]
    channel_scales = [S1_SCALE] * 3 + [AMSR2_SCALE] * 6 + [HIGHTSI_SCALE]

    bins = EVAL_BINS
    bin_centers = [(bins[i] + bins[i+1]) / 2 for i in range(len(bins)-1)]
    bin_labels = [f"{bins[i]:.0f}-{bins[i+1]:.0f}cm" for i in range(len(bins)-1)]

    t_flat = true_cm[..., 0].flatten()
    ice = t_flat > ice_thresh

    n_ch = test_imgs.shape[-1]
    fig, axes = plt.subplots(2, 5, figsize=(25, 10))
    axes = axes.ravel()

    for ch in range(n_ch):
        ch_flat = (test_imgs[..., ch].flatten() * channel_scales[ch])[ice]
        t_ice = t_flat[ice]

        bin_means, bin_stds, centers = [], [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (t_ice >= lo) & (t_ice < hi)
            if m.sum() < 50:
                continue
            bin_means.append(float(np.mean(ch_flat[m])))
            bin_stds.append(float(np.std(ch_flat[m])))
            centers.append((lo + hi) / 2)

        ax = axes[ch]
        ax.plot(centers, bin_means, "b-o", lw=2, ms=6)
        ax.fill_between(centers, np.array(bin_means) - np.array(bin_stds), np.array(bin_means) + np.array(bin_stds),
                        alpha=0.2, color="blue")
        ax.set_xticks(centers)
        ax.set_xticklabels(bin_labels, rotation=15, fontsize=7)
        ax.set_xlabel("True thickness bin")
        ax.set_ylabel("Mean signal (scaled units)")
        name = channel_names[ch] if ch < len(channel_names) else f"Channel {ch}"
        ax.set_title(name, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.4)

        #flag if last bin mean within 5% of peak
        if len(bin_means) >= 2:
            peak = max(bin_means)
            last = bin_means[-1]
            if abs(last - bin_means[-2]) / (abs(peak) + 1e-9) < 0.05:
                ax.set_facecolor("#fff8e1")
                ax.set_title(name + "\nPossible saturation", fontweight="bold", fontsize=8)

    fig.suptitle(f"Input Channel Signal vs True Thickness [{label}]", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"input_signal_vs_thickness_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Input signal analysis saved")


def channel_ablation_test(arch_name, weights_path, test_imgs, test_masks, out_dir, label=""):
    """Channel-group ablation on the selected run's FINAL EMA weights; each group is replaced by its test-set mean"""
    model = build_model(arch_name)
    model.load_weights(str(weights_path))
    true_cm = np.asarray(test_masks, dtype=np.float32) * MASK_SCALE
    channel_groups = {"SAR (ch 0-2)": list(range(0, 3)), "AMSR2 (ch 3-8)": list(range(3, 9)),
                      "HIGHTSI (ch 9)": [9], "SAR+AMSR2 (ch 0-8)": list(range(0, 9))}
    ice = true_cm[..., 0].flatten() > ICE_MIN_NORM * MASK_SCALE
    y_ice = true_cm[..., 0].flatten()[ice]
    m_base = (predict_dataset(model, test_imgs)[..., Q50] * MASK_SCALE).flatten()[ice]
    err_base = signed_error(m_base, y_ice)
    mae_base, bias_base = float(np.mean(np.abs(err_base))), float(np.mean(err_base))
    results = {"baseline": dict(MAE=mae_base, Bias=bias_base, MAE_delta=0.0)}
    for group_name, ch_list in channel_groups.items():
        imgs_ablated = np.array(test_imgs, dtype=np.float32, copy=True)
        for ch in ch_list:
            imgs_ablated[..., ch] = float(np.asarray(test_imgs[..., ch]).mean())
        m_abl = (predict_dataset(model, imgs_ablated)[..., Q50] * MASK_SCALE).flatten()[ice]
        del imgs_ablated
        err_abl = signed_error(m_abl, y_ice)
        results[group_name] = dict(MAE=float(np.mean(np.abs(err_abl))), Bias=float(np.mean(err_abl)),
                                   MAE_delta=float(np.mean(np.abs(err_abl))) - mae_base)
        print(f"  Ablation [{group_name}]: MAE={results[group_name]['MAE']:.2f}cm  "
              f"delta={results[group_name]['MAE_delta']:+.2f}cm  Bias={results[group_name]['Bias']:+.2f}cm")
    del model
    backend.clear_session()
    gc.collect()

    names = [k for k in results if k != "baseline"]
    deltas = [results[k]["MAE_delta"] for k in names]
    maes = [results[k]["MAE"] for k in names]
    colors = ["#C44E52" if d > 1.0 else "#4C72B0" for d in deltas]

    lines = [f"# Channel Ablation Test [{label}] (final EMA weights, mean replacement)\n",
             "Bias = pred − true (negative = underprediction)\n",
             "| Group | MAE (cm) | MAE delta | Bias (cm) |", "|---|---|---|---|",
             f"| baseline | {mae_base:.2f} | 0.00 | {bias_base:+.2f} |"]
    lines += [f"| {n} | {results[n]['MAE']:.2f} | {results[n]['MAE_delta']:+.2f} | {results[n]['Bias']:+.2f} |" for n in names]
    with open(out_dir / f"channel_ablation_{label}.md", "w") as f:
        f.write("\n".join(lines) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(names, deltas, color=colors, edgecolor="white")
    axes[0].axvline(0, color="black", lw=1)
    axes[0].set_xlabel("MAE increase when channel group removed (cm)")
    axes[0].set_title("Channel Ablation, MAE Delta", fontweight="bold")
    for i, (v, name) in enumerate(zip(deltas, names)):
        axes[0].text(v + 0.05, i, f"{v:+.2f}cm", va="center", ha="right", fontsize=9)
    axes[0].grid(True, linestyle=":", alpha=0.4, axis="x")

    axes[1].barh(names, maes, color="#DD8452", edgecolor="white")
    axes[1].axvline(mae_base, color="red", ls="--", lw=2, label=f"Baseline MAE={mae_base:.2f}cm")
    axes[1].set_xlabel("MAE (cm) with channel group removed")
    axes[1].set_title("Channel Ablation, Absolute MAE", fontweight="bold")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, linestyle=":", alpha=0.4, axis="x")

    fig.suptitle(f"Channel Ablation Test [{label}]\n"
                 f"Channels replaced with their mean value", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"channel_ablation_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()

    return results


def analyse_source_reliability_per_season(test_imgs, true_cm,
                                           season_idx, out_dir, label=""):
    """Computes Spearman correlation between each input channel group and true ice thickness, separately per season"""
    ice_thresh = ICE_MIN_NORM * MASK_SCALE

    channel_groups = {
        "SAR (mean ch 0-2)": (list(range(0, 3)), S1_SCALE),
        "AMSR2 (mean ch 3-8)": (list(range(3, 9)), AMSR2_SCALE),
        "HIGHTSI (ch 9)": ([9], HIGHTSI_SCALE)}

    season_order = ["formation", "peak", "melt_onset"]
    seasons_present = [s for s in season_order if s in season_idx]

    results = {g: {} for g in channel_groups}

    for sname in seasons_present:
        sidx = season_idx[sname]
        t_s = true_cm[sidx, :, :, 0].flatten()
        ice_s = t_s > ice_thresh
        t_ice = t_s[ice_s]

        for gname, (ch_list, scale) in channel_groups.items():
            # Mean across channels in group, scaled to physical units
            ch_data = np.mean(np.stack([test_imgs[sidx, ..., ch] * scale for ch in ch_list], axis=-1),
                              axis=-1).flatten()[ice_s]

            if len(t_ice) < 100:
                results[gname][sname] = dict(spearman=np.nan, p_value=np.nan, n=int(ice_s.sum()))
                continue

            n_sub = min(len(t_ice), 200_000)    #Subsample
            idx_s = np.random.choice(len(t_ice), n_sub, replace=False)
            r, p  = spearmanr(t_ice[idx_s], ch_data[idx_s])

            results[gname][sname] = dict(spearman = float(r), p_value = float(p), n = int(ice_s.sum()))

    #grouped bar chart, one group per channel, bars per season
    season_colors = {"formation": "#4C72B0", "peak": "#55A868", "melt_onset": "#C44E52"}

    fig, ax = plt.subplots(figsize=(12, 6))
    group_names = list(channel_groups.keys())
    x = np.arange(len(group_names))
    width = 0.25
    offsets = np.linspace(-width, width, len(seasons_present))

    for offset, sname in zip(offsets, seasons_present):
        r_vals = [results[g].get(sname, {}).get("spearman", np.nan) for g in group_names]
        bars = ax.bar(x + offset, r_vals, width, label=sname, color=season_colors.get(sname, "gray"),
                      alpha=0.85, edgecolor="white")
        for bar, v in zip(bars, r_vals):
            if not np.isnan(v):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.axhline(0, color="black", lw=1)
    ax.axhline(0.5, color="gray", ls="--", lw=1, alpha=0.5, label="r=0.5 reference")
    ax.set_xticks(x)
    ax.set_xticklabels(group_names, rotation=10)
    ax.set_ylabel("Spearman r (channel signal vs true thickness)")
    ax.set_ylim(-0.1, 1.0)
    ax.set_title(f"Input Source Reliability per Season [{label}]", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4, axis="y")
    plt.tight_layout()
    plt.savefig(out_dir / f"source_reliability_per_season_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()

    lines = [f"# Source Reliability per Season [{label}]\n",
             f"Spearman(channel signal, true thickness) on ice pixels\n",
             f"| Channel group | " +
             " | ".join(seasons_present) + " |",
             f"|---" * (len(seasons_present) + 1) + "|"]
    for gname in group_names:
        row = f"| {gname} |"
        for sname in seasons_present:
            r = results[gname].get(sname, {}).get("spearman", np.nan)
            row += f" {r:.3f} |" if not np.isnan(r) else " N/A |"
        lines.append(row)

    report = "\n".join(lines)
    print(f"\n{report}")
    with open(out_dir / f"source_reliability_per_season_{label}.md", "w") as f:
        f.write(report + "\n")

    return results


def analyse_error_vs_distance_to_edge(true_cm, ens_q50_cm, out_dir,
                                      label="", n_distance_bins=8):
    """Computes MAE and Bias as a function of distance from each ice pixel to the nearest ice edge.
    Distance is measured in pixels using Euclidean distance transform. Converted to approximate km using pixel_size_km.
    pixel_size_km: ground resolution"""
    ice_thresh = ICE_MIN_NORM * MASK_SCALE
    pixel_size_km = 0.5    #data resolution

    n_imgs = true_cm.shape[0]
    all_distances = []
    all_errors = []
    all_true = []

    for i in range(n_imgs):
        t_img = true_cm[i, :, :, 0]  #(H, W)
        m_img = ens_q50_cm[i]
        ice = t_img > ice_thresh

        if ice.sum() < 10:
            continue

        #distance transform; for each ice pixel, distance to nearest non-ice pixel, in pixels
        dist_map = distance_transform_edt(ice)  #(H, W)

        all_distances.append(dist_map[ice].flatten())
        all_errors.append(signed_error(m_img[ice], t_img[ice]).flatten())
        all_true.append(t_img[ice].flatten())

    if not all_distances:
        print("  Distance to edge: no valid images found")
        return None

    distances = np.concatenate(all_distances) * pixel_size_km  #in km
    errors = np.concatenate(all_errors)
    true_vals = np.concatenate(all_true)

    #bin by distance
    dist_max = np.percentile(distances, 98)
    bin_edges = np.linspace(0, dist_max, n_distance_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    mae_by_dist = []
    bias_by_dist = []
    n_by_dist = []

    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        m = (distances >= lo) & (distances < hi)
        if m.sum() < 50:
            mae_by_dist.append(np.nan)
            bias_by_dist.append(np.nan)
            n_by_dist.append(0)
            continue
        mae_by_dist.append(float(np.mean(np.abs(errors[m]))))
        bias_by_dist.append(float(np.mean(errors[m])))
        n_by_dist.append(int(m.sum()))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    ax.plot(bin_centers, mae_by_dist,  "b-o", lw=2, ms=6, label="MAE")
    ax.plot(bin_centers, bias_by_dist, "r-s", lw=2, ms=6, label="Bias")
    ax.axhline(0, color="black", lw=1)
    ax.set_xlabel("Distance to ice edge (km)")
    ax.set_ylabel("Error (cm)")
    ax.set_title("MAE and Bias vs Distance to Ice Edge", fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)

    #scatter: distance vs |error| colored by true thickness
    ax = axes[1]
    n_scatter = min(50_000, len(distances))
    idx_s = np.random.choice(len(distances), n_scatter, replace=False)
    sc = ax.scatter(distances[idx_s], np.abs(errors[idx_s]), c=true_vals[idx_s], cmap="Blues", s=2, alpha=0.3,
                    vmin=0, vmax=MASK_SCALE)
    plt.colorbar(sc, ax=ax, label="True thickness (cm)")
    ax.set_xlabel("Distance to ice edge (km)")
    ax.set_ylabel("|Error| (cm)")
    ax.set_title("Error vs Distance, coloured by True Thickness\nBlue=thin ice, dark=thick ice", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(f"Distance-to-Edge Error Analysis [{label}]", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"error_vs_distance_to_edge_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()

    lines = [f"# Error vs Distance to Ice Edge [{label}]\n",
             f"Pixel size assumed: {pixel_size_km}km\n",
             f"| Distance bin (km) | n pixels | MAE (cm) | Bias (cm) |",
             f"|---|---|---|---|"]
    for c, mae, bias, n in zip(bin_centers, mae_by_dist,
                                bias_by_dist, n_by_dist):
        if np.isnan(mae):
            continue
        lines.append(f"| {c:.1f} | {n:,} | {mae:.3f} | {bias:+.3f} |")

    report = "\n".join(lines)
    print(f"\n{report}")
    with open(out_dir / f"error_vs_distance_to_edge_{label}.md", "w") as f:
        f.write(report + "\n")

    return dict(bin_centers_km=bin_centers.tolist(), mae_by_dist=mae_by_dist, bias_by_dist=bias_by_dist, n_by_dist=n_by_dist)

