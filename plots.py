"""Figures"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib_scalebar.scalebar import ScaleBar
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

ICE_MIN_CM = ICE_MIN_NORM * MASK_SCALE
PIXEL_KM = 0.5 #pixel size of 500m grid
HH_DB = (-30.0, 0.0)  #dB bounds used to scale SAR HH to [0, 255] in the preprocessing
HV_DB = (-40.0, 0.0)  #dB bounds used to scale SAR HV to [0, 255]
SHOW_COLORBARS = True  # False: no colour bars
PANEL_INCHES = 4.2 #size of one panel
ICE_CMAP = LinearSegmentedColormap.from_list("ice_thickness", ["#00FFFF", "#00008B"], N=256)
LAND_RGB, WATER_RGB = (0.18, 0.18, 0.18), (0.75, 0.75, 0.75)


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


def cbar(ax, mappable, label=""):
    if not SHOW_COLORBARS:
        return
    cax = make_axes_locatable(ax).append_axes("right", size="4%", pad=0.03)
    cb = plt.colorbar(mappable, cax=cax)
    cb.ax.tick_params(labelsize=8)
    if label:
        cb.set_label(label, fontsize=8)
 
 
def no_cbar(ax):
    """keeps the colorbar space empty incase SHOW_COLOR>BARS=False, to keep the panel size same"""
    if not SHOW_COLORBARS:
        return
    make_axes_locatable(ax).append_axes("right", size="4%", pad=0.03).set_visible(False)
 
 
def note(ax, text):
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=8, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.75, lw=0))
 
 
def scalebar(ax):
    ax.add_artist(ScaleBar(PIXEL_KM, units="km", fixed_value=50, fixed_units="km", location="lower left",
                           box_alpha=0.75, color="black", font_properties={"size": 8}))
 
 
def sar_db(x, db_range):
    """Normalised SAR value (DN/255) back to sigma0 in dB, inverting the linear [lo, hi] dB -> [0, 255] scaling"""
    lo, hi = db_range
    return lo + x * (hi - lo)
 
 
def thickness_rgb(thick_cm, ref_cm, vmax, show_halluc=False):
    """Land dark grey, open water light grey, ice coloured on 2..vmax cm. With show_halluc, hallucinated ice
    is colored as ice"""
    land, water, ice = ref_cm == 0.0, (ref_cm > 0.0) & (ref_cm <= ICE_MIN_CM), ref_cm > ICE_MIN_CM
    rgb = np.zeros((*thick_cm.shape, 3), np.float32)
    col = ICE_CMAP(thick_cm / vmax)[..., :3]
    rgb[land], rgb[water], rgb[ice] = LAND_RGB, WATER_RGB, col[ice]
    if show_halluc:
        halluc = (land | water) & (thick_cm >= HALLUC_THRESH_CM)
        rgb[halluc] = col[halluc]
    return rgb
 
 
def masked_rgb(data, ice, cmap, vmax):
    rgb = plt.get_cmap(cmap)(data / vmax)[..., :3].astype(np.float32)
    rgb[~ice] = 0.18
    return rgb
 
 
def new_figure(n_rows, n_cols, panel_in=PANEL_INCHES):
    fig_w, fig_h = n_cols * (panel_in + 0.3), n_rows * panel_in + 0.9
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    fig.subplots_adjust(left=0.005, right=0.985, top=1 - 0.85 / fig_h, bottom=0.005, wspace=0.10, hspace=0.02)
    fig.title_y = 1 - 0.2 / fig_h 
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    return fig, axes
 
 
 
def plot_examples(rows, out_path, title, amsr2_lim):
    """7 columns: SAR HH, SAR HV, AMSR2 6.9GHz, HIGHTSI, reference, bestrun q50, error"""
    headers = ["SAR HH (dB)", "SAR HV (dB)", "AMSR2 6.9 GHz V-pol (K)", "HIGHTSI (cm)", "Reference (cm)",
               "Best-run q50 (cm)", "Error q50 - ref. (cm)"]
    fig, axes = new_figure(len(rows), 7)
    for r, d in enumerate(rows):
        img, t, qs = d["img"], d["true"], d["qs_best"]
        m = qs[..., Q50]
        ice = t > ICE_MIN_CM
        err = m - t
        vmax_t = max(MASK_UPPER_LIMIT, float(m.max()), float(t.max())) 
 
        ax = axes[r, 0]
        cbar(ax, ax.imshow(sar_db(img[..., 0], HH_DB), cmap="gray", vmin=HH_DB[0], vmax=HH_DB[1],
                           interpolation="nearest"))
        ax = axes[r, 1]
        cbar(ax, ax.imshow(sar_db(img[..., 1], HV_DB), cmap="gray", vmin=HV_DB[0], vmax=HV_DB[1],
                           interpolation="nearest"))
        ax = axes[r, 2]
        tb = img[..., 3] * AMSR2_SCALE / 100.0
        cbar(ax, ax.imshow(tb, cmap="viridis", vmin=amsr2_lim[0], vmax=amsr2_lim[1], interpolation="nearest"))
        ax = axes[r, 3]
        h = img[..., 9] * HIGHTSI_SCALE
        cbar(ax, ax.imshow(h, cmap=ICE_CMAP, vmin=0, vmax=vmax_t, interpolation="nearest"))
        ax = axes[r, 4]
        ax.imshow(thickness_rgb(t, t, vmax_t), interpolation="nearest")
        cbar(ax, plt.cm.ScalarMappable(cmap=ICE_CMAP, norm=plt.Normalize(0, vmax_t)))
        note(ax, d["ts"])
        ax = axes[r, 5]
        no_ice = ~ice
        h_px = no_ice & (m >= HALLUC_THRESH_CM)
        ax.imshow(thickness_rgb(m, t, vmax_t, show_halluc=True), interpolation="nearest")
        cbar(ax, plt.cm.ScalarMappable(cmap=ICE_CMAP, norm=plt.Normalize(0, vmax_t)))
        note(ax, f"halluc. {100 * h_px.sum() / max(no_ice.sum(), 1):.2f}% ({int(h_px.sum())} px)")
        ax = axes[r, 6]
        e_max = max(float(np.abs(err).max()), 1e-6)
        cbar(ax, ax.imshow(err, cmap="seismic", vmin=-e_max, vmax=e_max, interpolation="nearest"))
        if ice.any():
            note(ax, f"MAE (ice) {np.abs(err[ice]).mean():.2f} cm")
            
        ax_sbar = axes[-1, 0]
        scalebar(ax_sbar)
 
    for c, hd in enumerate(headers):
        axes[0, c].set_title(hd, fontsize=10, fontweight="bold")
    fig.suptitle(title, fontsize=12, fontweight="bold", y=fig.title_y)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
 
 
def plot_uncertainty(rows, out_path, title):
    """7 columns: reference, bestrun q50, ensemble q50, aleatoric IW, epistemic unc, total unc,
    80% coverage"""
    headers = ["Reference (cm)", "Best-run q50 (cm)", "Ensemble q50 (cm)", "Aleatoric, mean IW (cm)",
               "Epistemic, std of q50 (cm)", "Total (cm)", "Coverage, best-run [q10, q90]"]
    fig, axes = new_figure(len(rows), 7)
    for r, d in enumerate(rows):
        t = d["true"]
        ice = t > ICE_MIN_CM
        qs_runs = d["qs_runs"]
        ens = qs_runs.mean(axis=0)
        ala = (qs_runs[..., Q90] - qs_runs[..., Q10]).mean(axis=0)
        epi = qs_runs[..., Q50].std(axis=0)
        tot = np.sqrt(ala ** 2 + epi ** 2)
        best = d["qs_best"][..., Q50]
        vmax_t = max(MASK_UPPER_LIMIT, float(best.max()), float(ens[..., Q50].max()), float(t.max()))
        panels = [(t, "Blues", vmax_t, d["ts"]), (best, "Blues", vmax_t, None), (ens[..., Q50], "Blues", vmax_t, None),
                  (ala, "Reds", None, None), (epi, "Purples", None, None), (tot, "plasma", None, None)]
        for c, (data, cmap, vmax, txt) in enumerate(panels):
            ax = axes[r, c]
            vmax = vmax if vmax is not None else (max(float(data[ice].max()), 1e-6) if ice.any() else 1.0)
            ax.imshow(masked_rgb(data, ice, cmap, vmax), interpolation="nearest")
            cbar(ax, plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, vmax)))
            if ice.any():
                note(ax, (txt + "\n" if txt else "") + f"mean {data[ice].mean():.2f} cm")
 
        ax = axes[r, 6]
        q10, q90 = d["qs_best"][..., Q10], d["qs_best"][..., Q90]
        cov = ice & (t >= q10) & (t <= q90)
        rgb = np.zeros((*t.shape, 3), np.float32)
        rgb[cov, 1], rgb[ice & ~cov, 0] = 0.8, 0.9
        ax.imshow(rgb, interpolation="nearest")
        no_cbar(ax)
        if ice.any():
            note(ax, f"covered {100 * cov[ice].mean():.1f}%")
    for c, hd in enumerate(headers):
        axes[0, c].set_title(hd, fontsize=10, fontweight="bold")
    ax_sbar = axes[-1, 0]
    scalebar(ax_sbar)    
    fig.suptitle(title, fontsize=12, fontweight="bold", y=fig.title_y)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    
    
def plot_example_unc_sets(test_imgs, true_cm, qs_runs_norm, best_run_idx, filenames, chosen, out_dir, label,
                      n_groups=N_GROUPS, n_per_group=N_PER_GROUP):
    """Example and uncertainty plots for every set of n_per_group images in chosen group"""
    used = np.unique(np.asarray(chosen[:n_groups * n_per_group]))
    tb = np.asarray(test_imgs[used, ..., 3], dtype=np.float64) * AMSR2_SCALE / 100.0   #6.9GHz AMSR2 ch
    amsr2_lim = (float(tb.min()), float(tb.max()))
    for g in range(n_groups):
        idxs = chosen[g * n_per_group:(g + 1) * n_per_group]
        if not len(idxs):
            continue
        rows = [dict(img=np.asarray(test_imgs[i]), true=true_cm[i, ..., 0],
                     ts=f"{extract_timestamp_from_filename(filenames[i])} (idx {i})",
                     qs_best=qs_runs_norm[best_run_idx, i] * MASK_SCALE,
                     qs_runs=qs_runs_norm[:, i] * MASK_SCALE) for i in idxs]
        tag = f"{label}_set{g + 1:02d}"
        plot_examples(rows, out_dir / f"examples_{tag}.png",
                      f"Test examples, {label}, set {g + 1}", amsr2_lim)
        plot_uncertainty(rows, out_dir / f"uncertainty_maps_{tag}.png",
                         f"Uncertainty decomposition, {label}, set {g + 1}")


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

