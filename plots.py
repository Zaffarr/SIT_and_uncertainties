"""Figures"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm, ListedColormap
from scipy.stats import spearmanr, norm as sp_norm

from SIT_and_uncertainties.config import (QUANTILES, N_QUANTILES, Q10, Q25, Q50, Q75, Q90, MASK_SCALE, ICE_MIN_NORM, EVAL_BINS,
                              HALLUC_THRESH_CM, S1_SCALE, AMSR2_SCALE, HIGHTSI_SCALE)
from SIT_and_uncertainties.metrics import (signed_error, compute_quantile_coverage, compute_pinball_per_quantile,
                               compute_ece_quantile, compute_winkler_score)
from SIT_and_uncertainties.data import extract_timestamp_from_filename

#FOR PLOTTING
TOTAL_NEEDED = 100
N_GROUPS = 20
N_PER_GROUP = 5
MIN_THICK_IMGS = 25
THICK_THRESH_CM = 15.0


def plot_training_curves(hist, best_epoch, run_dir, title, final_metrics=None, panels=None):
    df = pd.DataFrame(hist)
    panels = panels or [("train_loss", "Train loss"), ("val_loss_full", "Val loss (full set)"),
              ("val_MAE_thick", "Val MAE thick (cm)"), ("val_bias_thick", "Val bias thick (cm)"),
              ("val_MAE_thin", "Val MAE thin (cm)"), ("val_bMAE_q50", "Val balanced MAE (cm)"),
              ("val_halluc", "Val hallucination rate"), ("val_cov80", "Val coverage 80%"), ("lr", "Learning rate")]
    n_rows = int(np.ceil(len(panels) / 3))
    fig, axes = plt.subplots(n_rows, 3, figsize=(18, 4 * n_rows))
    axes = axes.ravel()
    for ax, (key, panel_title) in zip(axes, panels):
        if key in df:
            ax.plot(df["epoch"], df[key], "o-", ms=3, label="raw (per epoch)")
            ax.axvline(best_epoch, color="green", ls="--", lw=1, label=f"best ep={best_epoch}")
            if final_metrics is not None and key in final_metrics:
                ax.plot([len(df)], [final_metrics[key]], "r*", ms=12, label="EMA final")
            ax.legend(fontsize=7)
        ax.set_title(panel_title)
        ax.grid(True, ls=":", alpha=0.4)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(run_dir / "training_curves.png", dpi=130)
    plt.close()

#plots after inference
def plot_scatter(true_cm, q50_cm, outdir, label=""):
    ice = true_cm.flatten() > ICE_MIN_NORM * MASK_SCALE
    t = true_cm.flatten()[ice]
    m = q50_cm.flatten()[ice]
    fig, ax = plt.subplots(figsize=(8, 8))
    hb = ax.hexbin(t, m, gridsize=80, cmap="YlOrRd", mincnt=1,
                   vmax=np.percentile(np.histogram2d(t,m,bins=80)[0].flatten(), 95))
    plt.colorbar(hb, ax=ax, label="Pixel count (95th pct)")
    ax.plot([0,MASK_SCALE],[0,MASK_SCALE],"k--",lw=2,alpha=0.7,label="Perfect")
    err = signed_error(m, t)
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err**2))
    bias = np.mean(err)
    ax.set_xlabel("True thickness (cm)")
    ax.set_ylabel("Predicted q50 (cm)")
    ax.set_title(f"q50 vs True [{label}]\nMAE={mae:.2f}cm RMSE={rmse:.2f}cm Bias={bias:+.2f}cm")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(outdir/f"scatter_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_quantile_coverage_curve(true_cm, qs_cm, outdir, label=""):
    """quantile coverage calibration curve"""
    tf_ = true_cm.flatten()
    qs_f = qs_cm.reshape(-1, N_QUANTILES) * MASK_SCALE
    ice = tf_ > ICE_MIN_NORM * MASK_SCALE
    tf_ = tf_[ice]
    qs_f = qs_f[ice]  #(N, Q)

    taus = np.asarray(QUANTILES, dtype=np.float64)  #(Q,)
    nom_levels = np.linspace(0.02, 0.98, 50)
    lo_taus = (1.0 - nom_levels) / 2.0   #(L,)
    hi_taus = 1.0 - lo_taus  #(L,)
    query_taus = np.concatenate([lo_taus, hi_taus])    #(2L,)

    def vectorized_interp(query, taus, qs_f):
        """query: (M,) array of tau values to interpolate at
           taus: (Q,) quantile levels
           qs_f: (N, Q) predicted quantile values per pixel
        Returns: (N, M) interpolated values, clamped at the ends"""
        idx = np.searchsorted(taus, query) - 1
        idx = np.clip(idx, 0, len(taus) - 2) #(M,)
        x0 = taus[idx]
        x1 = taus[idx + 1] 
        y0 = qs_f[:, idx]
        y1 = qs_f[:, idx + 1]
        frac = (query - x0) / np.maximum(x1 - x0, 1e-12)
        interp = y0 + frac[None, :] * (y1 - y0)
        #clamp outside the quantile range
        interp = np.where(query[None, :] <= taus[0], qs_f[:, 0:1], interp)
        interp = np.where(query[None, :] >= taus[-1], qs_f[:, -1:], interp)
        return interp

    all_q = vectorized_interp(query_taus, taus, qs_f) #(N, 2L)
    L = len(nom_levels)
    lo_q = all_q[:, :L] 
    hi_q = all_q[:, L:] 

    covered = (tf_[:, None] >= lo_q) & (tf_[:, None] <= hi_q)
    emp_cov = covered.mean(axis=0)
    ece = float(np.mean(np.abs(emp_cov - nom_levels)))

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot(nom_levels, emp_cov, "b-o", ms=3, lw=2, label="Model")
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal")
    over = emp_cov > nom_levels
    ax.fill_between(nom_levels, nom_levels, emp_cov, where=over, alpha=0.18, color="green", label="Underconfident")
    ax.fill_between(nom_levels, nom_levels, emp_cov, where=~over, alpha=0.18, color="red", label="Overconfident")
    for tau in QUANTILES:
        ax.axvline(tau, color="gray", lw=0.5, ls=":")
    ax.text(0.05, 0.92, f"ECE={ece:.2f}", transform=ax.transAxes, fontsize=11,
            bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title(f"Quantile Coverage Curve [{label}]", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(outdir / f"quantile_coverage_curve_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()
    return nom_levels.tolist(), emp_cov.tolist(), ece


def plot_interval_width_vs_error(true_cm, q50_cm, qs_cm, outdir, label=""):
    """Shows interval width [q10, q90] vs |error| per thickness bin.
    Spearman(IW, |error|) should be positive for a useful uncertainty estimate"""
    bin_colors = ["#2196F3", "#4CAF50", "#FF9800", "#F44336"]
    fig, ax = plt.subplots(figsize=(9, 7))
    tf_ = true_cm.flatten()
    mf = q50_cm.flatten()
    qs_f = qs_cm.reshape(-1, N_QUANTILES) * MASK_SCALE
    iw_all = qs_f[:, Q90] - qs_f[:, Q10]

    for (lo, hi), col in zip(zip(EVAL_BINS[:-1], EVAL_BINS[1:]), bin_colors):
        mk = (tf_ >= lo) & (tf_ < hi)
        if mk.sum() < 10: continue
        iw = iw_all[mk]
        ae = np.abs(signed_error(mf[mk], tf_[mk]))
        idx = np.random.choice(len(iw), min(len(iw), 1000), replace=False)
        ax.scatter(iw[idx], ae[idx], alpha=0.25, s=6, color=col, label=f"{lo:.0f}-{hi:.0f}cm")

    ice = tf_ > ICE_MIN_NORM * MASK_SCALE
    iw_ice = iw_all[ice]
    ae_ice = np.abs(signed_error(mf[ice], tf_[ice]))
    mv = max(np.percentile(iw_ice, 99), np.percentile(ae_ice, 99)) * 1.1
    xr = np.linspace(0, mv, 200)
    ax.plot(xr, xr, "k--", lw=1.5, alpha=0.6, label="IW=|error|")
    ax.plot(xr, 0.5 * xr, "k-",  lw=1.5, alpha=0.6, label="IW=2×|error|")
    r_all, _ = spearmanr(iw_ice[:100_000], ae_ice[:100_000])
    ax.set_xlabel("Interval width [q10,q90] (cm)")
    ax.set_ylabel("|Error| = |q50 - y| (cm)")
    ax.set_title(f"IW vs |Error| [{label}]\nSpearman r={r_all:.2f}")
    ax.legend(fontsize=9, markerscale=3)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xlim(0, mv)
    ax.set_ylim(0, mv)
    plt.tight_layout()
    plt.savefig(outdir/f"iw_vs_error_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_bin_performance_bars(true_cm, q50_cm, qs_cm, outdir, label=""):
    """Per-bin bar chart including MAE, RMSE, Bias, Pinball, MeanIW, Cov80, Cov50, Winkler, ECE"""
    tf_ = true_cm.flatten()
    mf = q50_cm.flatten()
    qs_f = qs_cm.reshape(-1, N_QUANTILES) * MASK_SCALE
    ice = tf_ > ICE_MIN_NORM * MASK_SCALE
    bins = EVAL_BINS
    blabels = [f"{bins[i]}-{bins[i+1]:.0f}cm" for i in range(len(bins)-1)]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    bin_data = {}
    for i, bname in enumerate(blabels):
        lo, hi = bins[i], bins[i+1]
        m = ice & (tf_ >= lo) & (tf_ < hi)
        if m.sum() < 20: continue
        t2 = tf_[m]
        m2 = mf[m]
        qs2 = qs_f[m]
        ei = signed_error(m2, t2)
        n = int(m.sum())
        iw = qs2[:, Q90] - qs2[:, Q10]
        pb = compute_pinball_per_quantile(t2, qs2)
        cov80 = compute_quantile_coverage(t2, qs2[:, Q10], qs2[:, Q90])
        cov50 = compute_quantile_coverage(t2, qs2[:, Q25], qs2[:, Q75])
        wink = compute_winkler_score(t2, qs2[:, Q10], qs2[:, Q90])
        ece, _ = compute_ece_quantile(t2, qs2)
        abs_ei = np.abs(ei)
        bin_data[bname] = dict(
            mae=float(abs_ei.mean()), mae_sem=float(abs_ei.std()/np.sqrt(n)), rmse=float(np.sqrt(np.mean(ei**2))),
            bias=float(ei.mean()), bias_sem=float(ei.std()/np.sqrt(n)), pinball=float(np.mean(list(pb.values()))),
            mean_iw=float(iw.mean()), cov80=cov80, cov50=cov50, winkler=wink, ece=ece, n=n)

    if not bin_data: return
    names = list(bin_data.keys())
    cols = colors[:len(names)]
    fig, axes = plt.subplots(2, 5, figsize=(28, 9))
    axes = axes.ravel()

    def _bar(ax, key, lab, err_key=None, hline=None, hline_lab=None):
        vals = [bin_data[b][key] for b in names]
        errs = [bin_data[b][err_key] for b in names] if err_key else None
        bars = ax.bar(names, vals, yerr=errs, capsize=4, color=cols, edgecolor="white", linewidth=1.2)
        if hline is not None:
            ax.axhline(hline, color="red", ls="--", lw=1.5, label=hline_lab)
            ax.legend(fontsize=8)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.02*max(np.abs(vals)),
                    f"{val:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
        ax.set_title(lab, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=15)

    _bar(axes[0], "n", "n samples")
    _bar(axes[1], "mae", "MAE (cm)",  err_key="mae_sem")
    _bar(axes[2], "rmse", "RMSE (cm)")
    _bar(axes[3], "bias", "Bias (cm, pred - true)", err_key="bias_sem")
    axes[3].axhline(0, color="black", lw=1)
    _bar(axes[4], "pinball", "Pinball (cm)")
    _bar(axes[5], "mean_iw", "Mean IW (cm)")
    _bar(axes[6], "cov80", "Coverage 80%", hline=0.80, hline_lab="Nominal 0.80")
    _bar(axes[7], "cov50", "Coverage 50%", hline=0.50, hline_lab="Nominal 0.50")
    _bar(axes[8], "winkler", "Winkler Score")
    _bar(axes[9], "ece", "ECE")

    fig.suptitle(f"Per-Bin Performance [{label}]", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(outdir/f"per_bin_performance_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_quantile_fan(true_cm, qs_cm, outdir, label="", n_samples=2000):
    """fan chart showing all 5 quantile predictions and spread vs true thickness"""
    ice = true_cm.flatten() > ICE_MIN_NORM * MASK_SCALE
    tf_ = true_cm.flatten()[ice]
    qs_f = qs_cm.reshape(-1, N_QUANTILES)[ice] * MASK_SCALE

    sort_idx = np.argsort(tf_)   #sort by true thickness
    if len(sort_idx) > n_samples:
        step = len(sort_idx) // n_samples  #stratified subsample
        sort_idx = sort_idx[::step][:n_samples]

    t_s = tf_[sort_idx]
    qs_s = qs_f[sort_idx]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.fill_between(t_s, qs_s[:, Q10], qs_s[:, Q90], alpha=0.25, color="steelblue", label="80% interval [q10,q90]")
    ax.fill_between(t_s, qs_s[:, Q25], qs_s[:, Q75], alpha=0.40, color="steelblue", label="50% interval [q25,q75]")
    ax.plot(t_s, qs_s[:, Q50], "b-", lw=1.5, label="q50 (median)")
    ax.plot([0, MASK_SCALE], [0, MASK_SCALE], "k--", lw=1.5, alpha=0.7, label="Perfect")
    ax.scatter(t_s, t_s, s=1, c="red", alpha=0.3, label="True values")
    ax.set_xlabel("True thickness (cm)")
    ax.set_ylabel("Predicted quantiles (cm)")
    ax.set_title(f"Quantile Fan Chart [{label}]\n(sorted by true thickness, {len(t_s)} samples)")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(outdir/f"quantile_fan_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_coverage_per_bin(true_cm, qs_cm, outdir, label=""):
    """Plot coverage at 50% and 80% nominal level per thickness bin with ideal lines at 0.50 and 0.80"""
    tf_ = true_cm.flatten()
    qs_f = qs_cm.reshape(-1, N_QUANTILES) * MASK_SCALE
    ice = tf_ > ICE_MIN_NORM * MASK_SCALE
    bins = EVAL_BINS
    blabels = [f"{bins[i]}-{bins[i+1]:.0f}cm" for i in range(len(bins)-1)]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    cov80s, cov50s, ns = [], [], []
    for i in range(len(bins)-1):
        lo, hi = bins[i], bins[i+1]
        m = ice & (tf_ >= lo) & (tf_ < hi)
        if m.sum() < 50:
            cov80s.append(np.nan)
            cov50s.append(np.nan)
            ns.append(0)
            continue
        t2  = tf_[m]
        qs2 = qs_f[m]
        cov80s.append(compute_quantile_coverage(t2, qs2[:, Q10], qs2[:, Q90]))
        cov50s.append(compute_quantile_coverage(t2, qs2[:, Q25], qs2[:, Q75]))
        ns.append(int(m.sum()))

    x = np.arange(len(blabels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(x - w/2, cov80s, w, label="Empirical 80%", color=colors[:len(blabels)], alpha=0.8)
    ax.bar(x + w/2, cov50s, w, label="Empirical 50%", color=colors[:len(blabels)], alpha=0.5)
    ax.axhline(0.80, color="blue",  ls="--", lw=1.5, label="Nominal 80%")
    ax.axhline(0.50, color="green", ls="--", lw=1.5, label="Nominal 50%")
    ax.set_xticks(x)
    ax.set_xticklabels(blabels, rotation=15)
    ax.set_ylabel("Coverage")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"Quantile Coverage per Bin [{label}]")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(outdir/f"coverage_per_bin_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_error_analysis(true_cm, q50_cm, outdir, label=""):
    tf_ = true_cm.flatten()
    mf = q50_cm.flatten()
    ice = tf_ > ICE_MIN_NORM * MASK_SCALE
    yi = tf_[ice]
    mi = mf[ice]
    err = signed_error(mi, yi)
    bins = EVAL_BINS
    blabels = [f"{bins[i]}-{bins[i+1]:.0f}cm" for i in range(len(bins)-1)]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    ax.hist(err, bins=60, color="steelblue", edgecolor="white", alpha=0.85, density=True)
    xr = np.linspace(err.min(), err.max(), 200)
    ax.plot(xr, sp_norm.pdf(xr, err.mean(), err.std()), "r-", lw=2)
    ax.axvline(0, color="black", ls="--", lw=1.2)
    ax.axvline(err.mean(), color="red", ls="-.", lw=1.5, label=f"Bias={err.mean():.2f}cm")
    ax.set_title("Error Distribution (q50 - y)\n>0 over, <0 under")
    ax.legend(fontsize=9)
    ax = axes[1]
    bin_errors, bin_labs = [], []
    for i, bname in enumerate(blabels):
        lo, hi = bins[i], bins[i+1]
        m = ice & (tf_ >= lo) & (tf_ < hi)
        if m.sum() < 10: continue
        bin_errors.append(signed_error(mf[m], tf_[m]))
        bin_labs.append(bname)
    bp = ax.boxplot(bin_errors, labels=bin_labs, patch_artist=True, medianprops=dict(color="red", lw=2))
    for patch, col in zip(bp["boxes"], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.axhline(0, color="black", ls="--", lw=1.5)
    ax.set_title("Error (q50 - y) Boxplots per Bin")
    ax.tick_params(axis="x", rotation=15)
    ax = axes[2]
    abs_err = np.sort(np.abs(err))
    cdf = np.arange(1, len(abs_err)+1) / len(abs_err)
    ax.plot(abs_err, cdf*100, "b-", lw=2)
    for pct in [50, 75, 90, 95]:
        v = np.percentile(np.abs(err), pct)
        ax.axvline(v, ls="--", lw=1, label=f"P{pct}={v:.2f}cm")
    ax.set_title("Cumulative |Error|")
    ax.legend(fontsize=9)
    ax.set_xlim(0)
    fig.suptitle(f"Error Analysis [{label}]", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(outdir/f"error_analysis_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_seasonal_bias_evolution(month_scores, out_dir, label="",
                                 month_scores_cal=None):
    """Line plot of MAE, bias, coverage and interval width across months, seasons and before and after CQR"""
    month_order = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    months_avail = [m for m in month_order if m in month_scores]
    if len(months_avail) < 2:
        return

    mae_vals = [month_scores[m]["MAE"] for m in months_avail]
    bias_vals = [month_scores[m]["Bias"] for m in months_avail]
    cov_vals = [month_scores[m]["Cov80"] for m in months_avail]
    iw_vals = [month_scores[m]["MeanIW"] for m in months_avail]

    cov_vals_cal = None #CQR calibrated versions (None if not provided)
    iw_vals_cal = None
    if month_scores_cal is not None:
        cov_vals_cal = [month_scores_cal.get(m, {}).get("Cov80", np.nan) for m in months_avail]
        iw_vals_cal = [month_scores_cal.get(m, {}).get("MeanIW", np.nan) for m in months_avail]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    x = np.arange(len(months_avail))

    def _shade_seasons(ax):
        n = len(months_avail)
        ax.axvspan(-0.5, min(1.5, n - 0.5), alpha=0.06, color="blue", label="Formation (Nov-Dec)")
        ax.axvspan(1.5, min(4.5, n - 0.5), alpha=0.06, color="gray", label="Peak (Jan-Mar)")
        ax.axvspan(4.5, n - 0.5, alpha=0.06, color="orange", label="Melt onset (Apr-May)")

    ax = axes[0, 0] #subplot1 MAE
    ax.plot(x, mae_vals, "b-o", lw=2, ms=7, label="MAE")
    for xi, v in zip(x, mae_vals):
        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    _shade_seasons(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(months_avail)
    ax.set_ylabel("MAE (cm)")
    ax.set_title("MAE by Month", fontweight="bold")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[0, 1]  #subplot2 bias
    ax.plot(x, bias_vals, "r-s", lw=2, ms=7, label="Bias")
    ax.axhline(0, color="black", lw=1, ls="--")
    for xi, v in zip(x, bias_vals):
        ax.text(xi, v, f"{v:+.2f}", ha="center", va="bottom", fontsize=8)
    _shade_seasons(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(months_avail)
    ax.set_ylabel("Bias cm (pred - true)")
    ax.set_title("Bias by Month", fontweight="bold")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[1, 0] #subplot3 Coverage 80%, before and after CQR
    ax.plot(x, cov_vals, "b-o", lw=2, ms=7, label="Before CQR")
    if cov_vals_cal is not None:
        ax.plot(x, cov_vals_cal, "g-^", lw=2, ms=7, label="After CQR", linestyle="--")
        ax.fill_between(x, cov_vals, cov_vals_cal, alpha=0.15, color="green", label="CQR improvement") # Shade the gap between before/after
    ax.axhline(0.80, color="red", ls="--", lw=1.5, label="Nominal 80%")
    for xi, v in zip(x, cov_vals):
        ax.text(xi, v - 0.03, f"{v:.2f}", ha="center", va="top", fontsize=7, color="blue")
    if cov_vals_cal is not None:
        for xi, v in zip(x, cov_vals_cal):
            if not np.isnan(v):
                ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="green")
    _shade_seasons(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(months_avail)
    ax.set_ylabel("Empirical 80% coverage")
    ax.set_ylim(0, 1.1)
    ax.set_title("Coverage 80% by Month\nBefore vs After CQR", fontweight="bold")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[1, 1] #subplot4 Interval width, before and after CQR
    ax.plot(x, iw_vals, "b-o", lw=2, ms=7, label="Before CQR")
    if iw_vals_cal is not None:
        ax.plot(x, iw_vals_cal, "g-^", lw=2, ms=7, label="After CQR", linestyle="--")
        ax.fill_between(x, iw_vals, iw_vals_cal, alpha=0.15, color="green", label="CQR expansion")
    for xi, v in zip(x, iw_vals):
        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="blue")
    if iw_vals_cal is not None:
        for xi, v in zip(x, iw_vals_cal):
            if not np.isnan(v):
                ax.text(xi, v + 0.3, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="green")
    _shade_seasons(ax)
    ax.set_xticks(x)
    ax.set_xticklabels(months_avail)
    ax.set_ylabel("Mean IW [q10, q90] (cm)")
    ax.set_title("Interval Width by Month\nBefore vs After CQR", fontweight="bold")
    ax.legend(fontsize=7, loc="best")
    ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(
        f"Seasonal Performance Evolution [{label}]\n"
        f"MAE and Bias panels: CQR has no effect (q50 unchanged)\n"
        f"Coverage and IW panels: before/after CQR shown", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"seasonal_evolution_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_seasonal_per_bin_bias(season_scores, out_dir, label=""):
    """MAE and bias grouped per thickness bin for each season.
    shows whether regime-wise errors and bias is uniform across seasons"""
    bins = ["2-5cm", "5-15cm", "15-30cm", "30-61cm"]
    seasons = list(season_scores.keys())
    if not seasons:
        return

    x = np.arange(len(bins))
    width = 0.8 / len(seasons)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"][:len(seasons)]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    for ax, metric, ylabel in [(axes[0], "Bias",  "Bias cm (pred - true)"), (axes[1], "MAE", "MAE (cm)")]:
        for i, (sname, col) in enumerate(zip(seasons, colors)):
            vals = [season_scores[sname]["per_bin"].get(b, {}).get(metric, np.nan)
                    for b in bins]
            bars = ax.bar(x + i * width, vals, width, label=sname, color=col, alpha=0.85, edgecolor="white")
            for bar, v in zip(bars, vals):
                if not np.isnan(v):
                    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                            f"{v:+.2f}" if metric == "Bias" else f"{v:.2f}", ha="center", va="bottom", fontsize=7)

        ax.axhline(0, color="black", lw=1)
        ax.set_xticks(x + width * len(seasons)/2)
        ax.set_xticklabels(bins, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{metric} per Bin by Season", fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(f"Seasonal Per-Bin Analysis [{label}]", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"seasonal_per_bin_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_per_bin_monthly_evolution(month_scores, out_dir, label=""):
    """2x2 grid, one subplot per thickness bin, each showing MAE (blue) and Bias (red) evolution across months.
    shows whether a bin's error/bias is stable through the season or concentrated in specific months"""
    month_order = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"]
    months_avail = [m for m in month_order if m in month_scores]
    if len(months_avail) < 2:
        return

    bins = ["2-5cm", "5-15cm", "15-30cm", "30-61cm"]
    x = np.arange(len(months_avail))

    def _shade_seasons(ax):
        n = len(months_avail)
        ax.axvspan(-0.5, min(1.5, n - 0.5), alpha=0.06, color="blue", label="Formation (Nov-Dec)")
        ax.axvspan(1.5, min(4.5, n - 0.5), alpha=0.06, color="gray", label="Peak (Jan-Mar)")
        ax.axvspan(4.5, n - 0.5, alpha=0.06, color="orange", label="Melt onset (Apr-May)")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes_flat = axes.ravel()

    for i, bin_name in enumerate(bins):
        ax = axes_flat[i]

        mae_vals = [month_scores[m].get("per_bin", {}).get(bin_name, {}).get("MAE", np.nan) for m in months_avail]
        bias_vals = [month_scores[m].get("per_bin", {}).get(bin_name, {}).get("Bias", np.nan) for m in months_avail]

        _shade_seasons(ax)
        ax.axhline(0, color="black", lw=1, ls="--", alpha=0.6)

        ax.plot(x, mae_vals, "b-o", lw=2, ms=6, label="MAE")
        ax.plot(x, bias_vals, "r-s", lw=2, ms=6, label="Bias")

        for xi, v in zip(x, mae_vals):
            if not np.isnan(v):
                ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="blue")
        for xi, v in zip(x, bias_vals):
            if not np.isnan(v):
                ax.text(xi, v, f"{v:+.2f}", ha="center", va="top", fontsize=7, color="red")

        ax.set_xticks(x)
        ax.set_xticklabels(months_avail)
        ax.set_ylabel("cm (Bias = pred - true)")
        ax.set_title(f"{bin_name}", fontweight="bold")
        ax.legend(fontsize=8, loc="best")
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(f"Per-Bin Monthly Evolution [{label}]\n"
                 f"MAE (blue) and Bias (red) per thickness bin, across the ice season", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"per_bin_monthly_evolution_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()


def plot_seasonal_scatter(true_cm, ens_q50_cm, season_idx,
                           out_dir, label=""):
    """One scatter subplot per season. Shows how the q50 vs true thickness relationship shifts across the
    ice season, to see if thick-ice underprediction is season-specific"""
    seasons = list(season_idx.keys())
    n = len(seasons)
    if n == 0:
        return

    fig, axes = plt.subplots(1, n, figsize=(8*n, 7))
    if n == 1:
        axes = [axes]
    ice_thresh = ICE_MIN_NORM * MASK_SCALE

    for ax, sname in zip(axes, seasons):
        idx = season_idx[sname]
        t = true_cm[idx].flatten()
        m = ens_q50_cm[idx].flatten()
        ice = t > ice_thresh
        t = t[ice]
        m = m[ice]

        hb = ax.hexbin(t, m, gridsize=60, cmap="YlOrRd", mincnt=1,
                       vmax=np.percentile(np.histogram2d(t, m, bins=60)[0].flatten(), 95))
        plt.colorbar(hb, ax=ax, label="Pixel count")
        ax.plot([0, MASK_SCALE], [0, MASK_SCALE], "k--", lw=1.5, alpha=0.7, label="Perfect")
        err = signed_error(m, t)
        mae = float(np.mean(np.abs(err)))
        bias = float(np.mean(err))
        ax.set_title(f"{sname}\nMAE={mae:.2f}cm  Bias={bias:+.2f}cm", fontweight="bold")
        ax.set_xlabel("True thickness (cm)")
        ax.set_ylabel("Predicted q50 (cm)")
        ax.legend(fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)

    fig.suptitle(f"Scatter by Season [{label}]", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"seasonal_scatter_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()

def _sample_indices_with_thick_quota(true_masks, n_avail, total_needed=100, min_thick=25,
                                     thick_thresh_cm=15.0, seed=0):
    rng = np.random.RandomState(seed)
    thick_flags = np.array([(true_masks[i, :, :, 0] >= thick_thresh_cm).any() for i in range(n_avail)])
    thick_idx = np.where(thick_flags)[0]
    other_idx = np.where(~thick_flags)[0]
    n_thick_target = min(min_thick, len(thick_idx), total_needed)
    chosen_thick = rng.choice(thick_idx, n_thick_target, replace=False) if n_thick_target > 0 else np.array([], dtype=int)
    n_remaining = total_needed - len(chosen_thick)
    pool = np.concatenate([other_idx, np.setdiff1d(thick_idx, chosen_thick)])
    chosen_rest = (rng.choice(pool, n_remaining, replace=len(pool) < n_remaining) if len(pool) > 0
                   else rng.choice(n_avail, n_remaining, replace=True))
    chosen = np.concatenate([chosen_thick, chosen_rest])
    rng.shuffle(chosen)
    return chosen


def _plot_examples_group(images_np, true_masks, q50_pred, qs_pred,
                         outdir, label, idxs, filenames):
    """8 columns: SAR, AMSR2, HIGHTSI, truth, q50, error, IW, coverage"""
    n = len(idxs)
    fig, axes = plt.subplots(n, 8, figsize=(24, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]
    ice_cmap = LinearSegmentedColormap.from_list("ice_thickness", ["#00FFFF", "#00008B"], N=256)

    def _make_thickness_rgb(thickness_cm, true_t_cm=None):
        ref = true_t_cm if true_t_cm is not None else thickness_cm
        land_px = ref == 0.0
        water_px = (ref > 0.0) & (ref <= 1.0)
        ice_px = ref > ICE_MIN_NORM * MASK_SCALE
        rgb = np.zeros((*thickness_cm.shape, 3), dtype=np.float32)
        ice_colors = ice_cmap(np.clip(thickness_cm / MASK_SCALE, 0.0, 1.0))[..., :3]
        rgb[land_px] = [0.18, 0.18, 0.18]
        rgb[water_px] = [0.75, 0.75, 0.75]
        rgb[ice_px] = ice_colors[ice_px]
        if true_t_cm is not None:
            halluc = (ref <= 1.0) & (thickness_cm >= HALLUC_THRESH_CM)
            rgb[halluc] = ice_colors[halluc]
        return rgb

    def _add_thickness_colorbar(ax):
        n_ice = 256
        all_c = np.vstack([[[0.18, 0.18, 0.18, 1.0]], [[0.75, 0.75, 0.75, 1.0]], ice_cmap(np.linspace(0, 1, n_ice))])
        cmap_cb = ListedColormap(all_c)
        bounds = np.linspace(0, 1, 2 + n_ice + 1)
        cb = plt.colorbar(plt.cm.ScalarMappable(cmap=cmap_cb, norm=BoundaryNorm(bounds, cmap_cb.N)), ax=ax, fraction=0.046)
        span = bounds[-1] - bounds[2]
        cb.set_ticks([bounds[0] + (bounds[1] - bounds[0]) / 2, bounds[1] + (bounds[2] - bounds[1]) / 2,
                      bounds[2] + span * 0.25, bounds[2] + span * 0.50, bounds[2] + span * 0.75,
                      bounds[-1] - span / n_ice])
        cb.set_ticklabels(["land", "water", f"{MASK_SCALE*0.25:.0f}cm", f"{MASK_SCALE*0.50:.0f}cm",
                           f"{MASK_SCALE*0.75:.0f}cm", f"{MASK_SCALE:.0f}cm"], fontsize=6)

    for row, idx in enumerate(idxs):
        img = images_np[idx]
        t = true_masks[idx, :, :, 0]
        m = q50_pred[idx, :, :, 0]
        iw = (qs_pred[idx, :, :, Q90] - qs_pred[idx, :, :, Q10]) * MASK_SCALE
        q10 = qs_pred[idx, :, :, Q10] * MASK_SCALE
        q90 = qs_pred[idx, :, :, Q90] * MASK_SCALE
        err = signed_error(m, t)
        ice = t > ICE_MIN_NORM * MASK_SCALE
        ts_label = extract_timestamp_from_filename(filenames[idx])

        axes[row, 0].imshow(np.clip(img[:, :, 0:3] * S1_SCALE, 0, 1))
        axes[row, 0].set_title("SAR (HH=R HV=G CC=B)", fontsize=7)
        axes[row, 1].imshow(np.clip(img[:, :, 3:6] * AMSR2_SCALE, 0, 1))
        axes[row, 1].set_title("AMSR2", fontsize=8)
        axes[row, 2].imshow(img[:, :, 9] * HIGHTSI_SCALE, cmap="cividis")
        axes[row, 2].set_title("HIGHTSI", fontsize=8)
        axes[row, 3].imshow(_make_thickness_rgb(t))
        axes[row, 3].set_title(f"True\n{ts_label}  (idx{idx})", fontsize=7)
        _add_thickness_colorbar(axes[row, 3])

        no_ice_px = t <= 1.0
        halluc_px = no_ice_px & (m >= HALLUC_THRESH_CM)
        halluc_pct = float(halluc_px.sum()) / float(no_ice_px.sum() + 1e-6) * 100
        axes[row, 4].imshow(_make_thickness_rgb(m, true_t_cm=t))
        axes[row, 4].set_title(f"q50, halluc={halluc_pct:.2f}% (n={int(halluc_px.sum())})", fontsize=7)
        _add_thickness_colorbar(axes[row, 4])

        mx_e = float(np.abs(err[ice]).max()) if ice.any() else 1.0
        mx_e = mx_e if mx_e > 0 else 1.0
        im = axes[row, 5].imshow(err, cmap="seismic", vmin=-mx_e, vmax=mx_e)
        axes[row, 5].set_title(f"Error (q50 - true)\nMAE={np.abs(err[ice]).mean():.2f}cm" if ice.any() else "Error", fontsize=8)
        plt.colorbar(im, ax=axes[row, 5], fraction=0.046)

        iw_masked = np.zeros((*t.shape, 3), dtype=np.float32)
        vmax_iw = 1.0
        if ice.any():
            vmax_iw = float(iw[ice].max()) if iw[ice].max() > 0 else 1.0
            iw_masked[ice] = plt.cm.YlOrRd(np.clip(iw / vmax_iw, 0.0, 1.0))[ice, :3]
        axes[row, 6].imshow(iw_masked)
        axes[row, 6].set_title(f"IW [q10,q90]\nmean={iw[ice].mean():.2f}cm" if ice.any() else "IW [q10,q90]", fontsize=8)
        sm_iw = plt.cm.ScalarMappable(cmap="YlOrRd", norm=plt.Normalize(vmin=0, vmax=vmax_iw))
        sm_iw.set_array([])
        plt.colorbar(sm_iw, ax=axes[row, 6], fraction=0.046)

        covered = ice & (t >= q10) & (t <= q90)
        cov_rgb = np.zeros((*t.shape, 3), dtype=np.float32)
        cov_rgb[covered, 1] = 0.8
        cov_rgb[ice & ~covered, 0] = 0.9
        axes[row, 7].imshow(cov_rgb)
        cov_frac = float(covered[ice].mean()) if ice.any() else 0.0
        axes[row, 7].set_title(f"Coverage [q10,q90]\ngreen={cov_frac*100:.2f}  red={(1-cov_frac)*100:.2f}", fontsize=8)
        for c in range(8):
            axes[row, c].axis("off")
    plt.suptitle(f"Examples [{label}], images {list(idxs)}", fontsize=12)
    plt.tight_layout()
    plt.savefig(outdir / f"examples_{label}.png", bbox_inches="tight", dpi=120)
    plt.close()


def plot_examples(images_np, true_masks, q50_pred, qs_pred, outdir, filenames, chosen, label="",
                  n_groups=N_GROUPS, n_per_group=N_PER_GROUP):
    for g in range(n_groups):
        idxs = chosen[g * n_per_group:(g + 1) * n_per_group]
        if len(idxs):
            _plot_examples_group(images_np, true_masks, q50_pred, qs_pred, outdir, f"{label}_set{g+1:02d}", idxs, filenames)


def _plot_uncertainty_maps_group(true_masks, best_run_q50_cm, avg_q50_cm,
                                 ala_iw_cm, epi_std_cm, tot_unc_cm,
                                 outdir, label, idxs, filenames):
    n = len(idxs)
    fig, axes = plt.subplots(n, 6, figsize=(20, 4 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    def _masked(data, ice, cmap_name, vmax):
        rgb = plt.get_cmap(cmap_name)(np.clip(data / vmax, 0.0, 1.0))[..., :3].astype(np.float32)
        rgb[~ice] = 0.18
        return rgb

    for row, idx in enumerate(idxs):
        t = true_masks[idx, :, :, 0] * MASK_SCALE
        ice = t > (ICE_MIN_NORM * MASK_SCALE)
        ts_label = extract_timestamp_from_filename(filenames[idx])
        b_q50, a_q50 = best_run_q50_cm[idx], avg_q50_cm[idx]
        ala, epi, tot = ala_iw_cm[idx], epi_std_cm[idx], tot_unc_cm[idx]
        for col, (data, cmap, title) in enumerate([
                (t, "Blues", f"True\n{ts_label}  (idx{idx})"),
                (b_q50, "Blues", f"Best run q50\n{b_q50[ice].mean():.2f}cm mean"),
                (a_q50, "Blues", f"Ensemble q50\n{a_q50[ice].mean():.2f}cm mean"),
                (ala, "Reds", f"Aleatoric (IW)\n{ala[ice].mean():.2f}cm mean"),
                (epi, "Purples", f"Epistemic (std)\n{epi[ice].mean():.2f}cm mean"),
                (tot, "plasma", f"Total unc\n{tot[ice].mean():.2f}cm mean")]):
            vmax = MASK_SCALE if cmap == "Blues" else (float(data[ice].max()) if ice.any() and data[ice].max() > 0 else 1.0)
            axes[row, col].imshow(_masked(data, ice, cmap, vmax))
            axes[row, col].set_title(title, fontsize=9)
            axes[row, col].axis("off")
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=vmax))
            sm.set_array([])
            plt.colorbar(sm, ax=axes[row, col], fraction=0.046)
    plt.suptitle(f"Uncertainty decomposition [{label}]", fontsize=12)
    plt.tight_layout()
    plt.savefig(outdir / f"uncertainty_maps_{label}.png", bbox_inches="tight", dpi=120)
    plt.close()


def plot_uncertainty_maps(true_masks, best_run_q50_cm, avg_q50_cm, ala_iw_cm, epi_std_cm, tot_unc_cm, outdir, filenames,
                          chosen, label="", n_groups=N_GROUPS, n_per_group=N_PER_GROUP):
    for g in range(n_groups):
        idxs = chosen[g * n_per_group:(g + 1) * n_per_group]
        if len(idxs):
            _plot_uncertainty_maps_group(true_masks, best_run_q50_cm, avg_q50_cm, ala_iw_cm, epi_std_cm, tot_unc_cm,
                                         outdir, f"{label}_set{g+1:02d}", idxs, filenames)


def _plot_hallucination_group(true_cm, best_q50_cm, test_imgs, idxs,
                              per_image_rate, per_image_n, ice_thresh,
                              hallucination_thresh_cm, out_dir, label):
    n_examples = len(idxs)
    fig, axes = plt.subplots(n_examples, 4, figsize=(20, n_examples * 4))
    if n_examples == 1:
        axes = axes[np.newaxis, :]
    for row, idx in enumerate(idxs):
        t_img = true_cm[idx, :, :, 0]
        m_img = best_q50_cm[idx]
        no_ice_map = t_img <= ice_thresh
        h_map = no_ice_map & (m_img >= hallucination_thresh_cm)
        axes[row, 0].imshow(test_imgs[idx, :, :, 0] * S1_SCALE, cmap="gray")
        axes[row, 0].set_title(f"SAR HH img={idx}", fontsize=8)
        axes[row, 1].imshow(t_img, cmap="Blues", vmin=0, vmax=MASK_SCALE)
        axes[row, 1].set_title("True thickness", fontsize=8)
        im = axes[row, 2].imshow(m_img, cmap="Blues", vmin=0, vmax=MASK_SCALE)
        axes[row, 2].set_title("q50 prediction", fontsize=8)
        plt.colorbar(im, ax=axes[row, 2], fraction=0.046)
        rgb = np.zeros((*t_img.shape, 3), dtype=np.float32)
        rgb[t_img > ice_thresh, 2] = 0.6
        rgb[no_ice_map & ~h_map] = 0.85
        rgb[h_map] = [1.0, 0.0, 0.0]
        axes[row, 3].imshow(rgb)
        axes[row, 3].set_title(f"Hallucination (red)\nrate={per_image_rate[idx]*100:.2f}%  n={per_image_n[idx]:,}", fontsize=8)
        for c in range(4):
            axes[row, c].axis("off")
    fig.suptitle(f"Ice Hallucination, Worst Images [{label}], images {list(idxs)}", fontsize=10, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"hallucination_examples_{label}.png", bbox_inches="tight", dpi=120)
    plt.close()


def plot_cqr_before_after(true_cm_eval, qs_norm_raw_eval, qs_norm_adj_eval,
                          out_dir, label=""):
    tf_ = true_cm_eval.flatten()
    qs_r = qs_norm_raw_eval.reshape(-1, N_QUANTILES) * MASK_SCALE
    qs_a = qs_norm_adj_eval.reshape(-1, N_QUANTILES) * MASK_SCALE
    ice = tf_ > ICE_MIN_NORM * MASK_SCALE
    bins = EVAL_BINS
    blabels = [f"{bins[i]}-{bins[i+1]:.0f}cm" for i in range(len(bins)-1)]
    cov80_raw, cov80_adj, iw_raw, iw_adj = [], [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = ice & (tf_ >= lo) & (tf_ < hi)
        if m.sum() < 50:
            for lst in [cov80_raw, cov80_adj, iw_raw, iw_adj]:
                lst.append(np.nan)
            continue
        cov80_raw.append(compute_quantile_coverage(tf_[m], qs_r[m, Q10], qs_r[m, Q90]))
        cov80_adj.append(compute_quantile_coverage(tf_[m], qs_a[m, Q10], qs_a[m, Q90]))
        iw_raw.append(float(np.mean(qs_r[m, Q90] - qs_r[m, Q10])))
        iw_adj.append(float(np.mean(qs_a[m, Q90] - qs_a[m, Q10])))
    ece_raw, _ = compute_ece_quantile(tf_[ice], qs_r[ice])
    ece_adj, _ = compute_ece_quantile(tf_[ice], qs_a[ice])
    x = np.arange(len(blabels))
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, raw, adj, ylabel, title in [(axes[0], cov80_raw, cov80_adj, "Empirical 80% coverage", "Coverage per Bin"),
                                         (axes[1], iw_raw, iw_adj, "Mean interval width [q10, q90] (cm)", "Interval Width per Bin")]:
        ax.bar(x - w/2, raw, w, label="Before CQR", color="#4C72B0", alpha=0.85)
        ax.bar(x + w/2, adj, w, label="After CQR", color="#55A868", alpha=0.85)
        if "Coverage" in title:
            ax.axhline(0.80, color="red", ls="--", lw=1.5, label="Nominal 0.80")
            ax.set_ylim(0, 1.1)
        ax.set_xticks(x)
        ax.set_xticklabels(blabels, rotation=15)
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nBefore vs After CQR", fontweight="bold")
        ax.legend(fontsize=9)
        ax.grid(True, linestyle=":", alpha=0.4)
    fig.suptitle(f"CQR Calibration Results [{label}]  CE before={ece_raw:.3f}  after={ece_adj:.3f}",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_dir / f"cqr_before_after_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()
    return dict(cov80_before=cov80_raw, cov80_after=cov80_adj, iw_before=iw_raw, iw_after=iw_adj,
                ece_before=ece_raw, ece_after=ece_adj)


def plot_cqr_score_distribution(scores, q_hat_cm, out_dir, label=""):
    """Distribution of CQR non-conformity scores on cal set. Shows how much the raw intervals needed to expand
    and where thick ice q_hat sits. Negative scores = already covered; positive = needed expansion"""
    scores_cm = scores * MASK_SCALE
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(scores_cm, bins=100, color="steelblue", alpha=0.75, edgecolor="white", density=True)
    ax.axvline(0, color="black", ls="--", lw=1.2, label="Score=0 (exact boundary)")
    ax.axvline(q_hat_cm, color="red", ls="-", lw=2, label=f"thick ice q_hat = {q_hat_cm:.2f} cm")
    for pct, col in [(50, "orange"), (80, "purple"), (95, "brown")]:
        v = float(np.percentile(scores_cm, pct))
        ax.axvline(v, color=col, ls=":", lw=1.2, label=f"P{pct} = {v:.2f} cm")
    already_covered = float(np.mean(scores_cm <= 0)) * 100
    ax.set_xlabel("Non-conformity score (cm)\nNegative = already covered, Positive = needed expansion")
    ax.set_ylabel("Density")
    ax.set_title(f"CQR Score Distribution [{label}]\n{already_covered:.2f}% of cal ice pixels already inside raw [q10, q90]")
    ax.legend(fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / f"cqr_score_distribution_{label}.png", dpi=150, bbox_inches="tight")
    plt.close()

