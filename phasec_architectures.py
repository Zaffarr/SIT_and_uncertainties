"""Final phase: architecture comparison and full evaluation (sea-ice thickness, quantile regression, loss E)

Protocol (identical to the loss ablation and the HPO):
  - Loss E with the HPO-selected hyperparameters (trial 14).
  - 40 epochs x 350 steps, cosine LR decay 3e-5 -> 1e-7, no early stopping, no plateau scheduling.
  - EMA of the trainable weights (momentum 0.99943, ~5-epoch window). The FINAL EMA weights are the primary model for
    every comparison and every downstream analysis (CQR, seasonal, physical, figures).
  - The validation-loss-best raw checkpoint (project loss on the full validation set) is saved per run and evaluated
    on test as a sensitivity analysis only.
  - 5 seeds per architecture (17*r + 42 = 42, 59, 76, 93, 110), paired across architectures.
  - Head bias -2.46, weight table from training split.
  - Hallucination: q50 >= 2 cm on no-ice pixels (y <= 1 cm: open water AND land), used everywhere.

Architectures (all single encoder / single decoder, same quantile head):
  unet, unet_attn_bottleneck, unet_attn_c3, attention_unet, convnext_unet, hrnet, cross_attn_hybrid, physics_gated

Modes:
  train: train NUM_RUNS seeds of one architecture, evaluate on test, CQR, analyses, result bundle
  aggregate: collect all architectures; pre-stated VALIDATION-based selection of the operational model; test tables
              (final EMA weights) with paired differences vs the reference U-Net; sensitivity tables (best checkpoint)
"""

import gc
import json
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import backend
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import TerminateOnNaN
from pathlib import Path
from datetime import datetime as dt

from SIT_and_uncertainties.config import (IMG_FULL, N_QUANTILES, EPOCHS, STEPS_PER_EPOCH, BATCH_SIZE, LR_INIT, LR_MIN, GRAD_CLIP,
                              EMA_MOMENTUM, DETERMINISTIC_PIPELINE, Q10, Q25, Q50, Q75, Q90, MASK_SCALE,
                              MASK_UPPER_LIMIT, TCU_SCALE, ICE_MIN_NORM, EVAL_BINS, OVERSAMPLE_ALPHA, VAL_ID_MIN,
                              VAL_ID_MAX, HALLUC_THRESH_CM, HEAD_BIAS_INIT, SMOOTHING, CQR_ALPHA, CQR_SPLIT_INDEX,
                              LOSS_E_PARAMS, run_seed)
from SIT_and_uncertainties.data import (cache_tfrecord_to_nvme, cache_timestamps_from_tfrecord, cache_bounds_to_nvme,
                            assign_seasons, assign_months, split_test_by_timestamp, build_full_image_dataset,
                            split_train_val)
from SIT_and_uncertainties.losses import LOSS_CONFIGS, get_or_compute_pixel_counts, build_per_value_weight_table, make_quantile_loss
from SIT_and_uncertainties.models import build_model, predict_dataset
from SIT_and_uncertainties.training import EMAValidation, make_lr_schedule, setup_gpu
from SIT_and_uncertainties.metrics import (compute_metrics, per_run_summary, compute_report_all_scores, diagnose_quantiles_per_bin,
                               compute_pinball_per_quantile, compute_interval_width_spearman, compute_discard_curve,
                               compute_quantile_coverage, compute_winkler_score, compute_ece_per_bin)
from SIT_and_uncertainties.calibration import compute_cqr_adjustment_per_bin, apply_cqr_per_bin, validate_intervals_with_bounds
from SIT_and_uncertainties.analysis import (compute_seasonal_metrics, benchmark_inference_cost, ensemble_size_sensitivity,
                                analyse_ice_hallucination, compute_hightsi_baseline, analyse_input_signal_vs_thickness,
                                channel_ablation_test, analyse_source_reliability_per_season,
                                analyse_error_vs_distance_to_edge)
from SIT_and_uncertainties.plots import (plot_training_curves, plot_scatter, plot_error_analysis, plot_quantile_coverage_curve,
                             plot_interval_width_vs_error, plot_per_bin_performance_bars, plot_quantile_fan,
                             plot_coverage_per_bin, plot_examples, plot_uncertainty_maps,
                             _sample_indices_with_thick_quota, plot_cqr_score_distribution, plot_cqr_before_after,
                             plot_seasonal_bias_evolution, plot_seasonal_per_bin_bias, plot_seasonal_scatter,
                             plot_per_bin_monthly_evolution, TOTAL_NEEDED, N_PER_GROUP, MIN_THICK_IMGS, THICK_THRESH_CM)

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["train", "aggregate"], required=True)
parser.add_argument("--arch_name", default=None)
parser.add_argument("--num_runs", type=int, default=5)
parser.add_argument("--train_tfrecord", default=None)
parser.add_argument("--test_tfrecord", default=None)
parser.add_argument("--test_bounds_tfrecord", default=None)
parser.add_argument("--nvme_dir", default=None)
args = parser.parse_args()

RESULTS_ROOT = Path("/home/SIT/arch_comparison")
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
COUNTS_CACHE_DIR = RESULTS_ROOT / "counts_cache_dir" #on /scratch (NVMe is wiped after the job)
COUNTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

NUM_RUNS = args.num_runs
if args.mode == "train":
    if args.arch_name is None or args.train_tfrecord is None or args.test_tfrecord is None or args.nvme_dir is None:
        parser.error("--arch_name, --train_tfrecord, --test_tfrecord and --nvme_dir are required for train")
    ARCH_NAME = args.arch_name
    OUTDIR = RESULTS_ROOT / ARCH_NAME
    OUTDIR.mkdir(parents=True, exist_ok=True)
    TRAIN_FILE = Path(args.train_tfrecord)
    TEST_FILE = Path(args.test_tfrecord)
    TEST_BOUNDS_FILE = (Path(args.test_bounds_tfrecord) if args.test_bounds_tfrecord else None)
    NVME_DIR = Path(args.nvme_dir)
    setup_gpu()

#Loss E hyperparameters: HPO trial 14 (config.LOSS_E_PARAMS)
BACKGROUND_PENALTY = LOSS_E_PARAMS["background_penalty"]
THICK_BOOST = LOSS_E_PARAMS["thick_boost"]
RATIO_FACTOR = LOSS_E_PARAMS["ratio_factor"]

#Model selection (aggregate mode): pre-stated rule on VALIDATION metrics of the final EMA weights
REFERENCE_ARCH = "unet"
SELECTION_RULE_TEXT = (
    "Validation metrics of the final EMA weights, paired over the shared seeds. "
    "1) Lowest mean thick-ice MAE (30-61.1 cm). Architectures whose paired difference to that architecture is "
    "within seed noise (|mean paired difference| < SD of the paired differences) are treated as equivalent. "
    "2) Among the equivalent ones, lowest mean hallucination rate; architectures within seed noise of it on "
    "hallucination are again treated as equivalent. "
    "3) Among those, the lowest inference time per image (then fewer parameters).")

PER_VALUE_WEIGHT_TABLE = None
LOSS_FN = None


#training
def train_one_run(arch_name, train_ds, val_imgs, val_masks, run_dir, run_idx, seed):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "val_log.txt").unlink(missing_ok=True)
    model = build_model(arch_name)
    if run_idx == 0:
        model.summary(line_length=100)
    lr_schedule = make_lr_schedule()
    model.compile(optimizer=Adam(learning_rate=lr_schedule, clipnorm=GRAD_CLIP), loss=LOSS_FN)

    cb = EMAValidation(val_imgs, val_masks, log_path=run_dir / "val_log.txt", lr_schedule=lr_schedule,
                       monitor="val_loss_full", best_path=run_dir / "best_valloss.weights.h5",
                       final_path=run_dir / "final_ema.weights.h5",
                       loss_params=dict(weight_table=PER_VALUE_WEIGHT_TABLE, **LOSS_E_PARAMS), tag="ValLossCB")
    model.fit(train_ds, epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, callbacks=[cb, TerminateOnNaN()], verbose=2)

    pd.DataFrame(cb.history).to_csv(run_dir / "epoch_metrics.csv", index=False)
    plot_training_curves(cb.history, cb.best_epoch, run_dir, f"{arch_name} run {run_idx}",
                         final_metrics=cb.final_metrics)
    best_metrics = {k: v for k, v in cb.history[cb.best_epoch - 1].items() if k != "epoch"}
    summary = dict(run=run_idx, seed=seed, best_epoch=int(cb.best_epoch), final_epoch=len(cb.history),
                   final_val_metrics=cb.final_metrics, best_val_metrics=best_metrics,
                   best_path=str(cb.best_path), final_path=str(cb.final_path))
    with open(run_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"  Run {run_idx}: final EMA val_loss_full={cb.final_metrics['val_loss_full']:.4f} "
          f"MAE_thick={cb.final_metrics['val_MAE_thick']:.2f}cm halluc={cb.final_metrics['val_halluc']*100:.2f}% | "
          f"best raw val_loss ep={cb.best_epoch}")
    return model, summary


def save_metrics(single_metrics, mean_metrics, std_metrics,
                 results_dir, arch_name, num_runs):
    path = results_dir / f"report_{arch_name}_{dt.now().strftime('%Y%m%d_%H%M%S')}.md"
    lines = [f"# Evaluation Report, {arch_name} (quantile regression)\n",
             f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
             f"Loss function hyperparamters are:",
             f"Background Penalty={BACKGROUND_PENALTY}, Thick ice boost={THICK_BOOST}, Ratio factor={RATIO_FACTOR}",
             "## Single best run\n"]
    for k, v in single_metrics.items():
        lines.append(f"  {k}: {v:.2f}")
    lines += [f"\n## Mean over {num_runs} runs\n"]
    for k in mean_metrics:
        lines.append(f"  {k}: {mean_metrics[k]:.2f} +- {std_metrics[k]:.2f}")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Report saved: {path}")


def write_config_json():
    cfg = dict(arch=ARCH_NAME, num_runs=NUM_RUNS, seeds=[run_seed(r) for r in range(NUM_RUNS)], epochs=EPOCHS,
               steps_per_epoch=STEPS_PER_EPOCH, batch_size=BATCH_SIZE, lr_init=LR_INIT, lr_min=LR_MIN,
               lr_schedule="cosine", grad_clip=GRAD_CLIP, ema_momentum=EMA_MOMENTUM, primary_weights="final EMA",
               sensitivity_weights="best raw checkpoint on full-validation loss", loss="E",
               background_penalty=BACKGROUND_PENALTY, thick_boost=THICK_BOOST, ratio_factor=RATIO_FACTOR,
               smoothing=SMOOTHING, head_bias_init=HEAD_BIAS_INIT, oversample_alpha=OVERSAMPLE_ALPHA,
               deterministic_pipeline=DETERMINISTIC_PIPELINE, val_id_range=[VAL_ID_MIN, VAL_ID_MAX],
               halluc_definition=f"q50 >= {HALLUC_THRESH_CM} cm on no-ice pixels (land and open water)",
               cqr="Mondrian by predicted q50 bin, alpha=0.2", date=dt.now().strftime("%Y-%m-%d %H:%M:%S"))
    with open(OUTDIR / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)


#main training loop
def run_train_mode():
    global PER_VALUE_WEIGHT_TABLE, LOSS_FN
    print(f"[{dt.now()}] Final phase, arch: {ARCH_NAME} | NUM_RUNS={NUM_RUNS} | loss E (bg={BACKGROUND_PENALTY:.4f}, "
          f"tb={THICK_BOOST:.4f}, rf={RATIO_FACTOR:.4f})")
    write_config_json()

    train_all_imgs, train_all_masks, train_filenames = cache_tfrecord_to_nvme(TRAIN_FILE, NVME_DIR, "train")
    test_all_imgs, test_all_masks, test_filenames = cache_tfrecord_to_nvme(TEST_FILE, NVME_DIR, "test")

    tr_imgs, tr_masks, val_imgs, val_masks = split_train_val(train_all_imgs, train_all_masks, train_filenames)

    #weight table
    PER_VALUE_WEIGHT_TABLE = build_per_value_weight_table(get_or_compute_pixel_counts(tr_masks, TRAIN_FILE,
                                                                                      COUNTS_CACHE_DIR))
    LOSS_FN = make_quantile_loss(**LOSS_CONFIGS["E"], weight_table=PER_VALUE_WEIGHT_TABLE, **LOSS_E_PARAMS)

    test_timestamps = cache_timestamps_from_tfrecord(TEST_FILE, NVME_DIR, "test")
    months, seasons, season_idx = assign_seasons(test_timestamps)
    _, month_idx = assign_months(test_timestamps)

    has_bounds = (TEST_BOUNDS_FILE is not None and TEST_BOUNDS_FILE.exists())
    test_lower_all = test_upper_all = None
    if has_bounds:
        test_lower_all, test_upper_all = cache_bounds_to_nvme(TEST_BOUNDS_FILE, NVME_DIR, "test_bounds")
    else:
        print("  No bounds file provided, skipping bounds validation")

    cal_idx, eval_idx = split_test_by_timestamp(len(test_all_imgs), split_index=CQR_SPLIT_INDEX)
    test_imgs, test_masks = test_all_imgs, test_all_masks
    cal_masks = test_all_masks[cal_idx]
    if has_bounds:
        cal_lower, cal_upper = test_lower_all[cal_idx], test_upper_all[cal_idx]
        eval_lower, eval_upper = test_lower_all[eval_idx], test_upper_all[eval_idx]

    print(f"  Train: {len(tr_imgs)}  Val: {len(val_imgs)}  Test: {len(test_imgs)}  "
          f"(cal {len(cal_idx)}, eval {len(eval_idx)})")

    tr_imgs_tf = tf.constant(tr_imgs)
    tr_masks_tf = tf.constant(tr_masks)

    N = len(test_imgs)
    qs_all_runs, metrics_list, pb_per_run, val_scores = [], [], [], []
    run_summaries, per_run_test_final, per_run_test_best = [], [], []
    ens_best_sum = np.zeros((N, *IMG_FULL, N_QUANTILES), dtype=np.float32)
    cost_metrics = None
    best_run_data = {}
    true_cm = np.asarray(test_masks, dtype=np.float32) * MASK_SCALE  # (N,H,W,1) cm

    for run in range(NUM_RUNS):
        seed = run_seed(run)
        print(f"\n=== {ARCH_NAME} RUN {run} (seed {seed}) ===")
        backend.clear_session()
        gc.collect()
        tf.keras.utils.set_random_seed(seed) 
        train_ds = build_full_image_dataset(tr_imgs_tf, tr_masks_tf, masks_np_for_weights=tr_masks, seed=seed)

        model, rs = train_one_run(ARCH_NAME, train_ds, val_imgs, val_masks, OUTDIR / f"run_{run}", run, seed)
        run_summaries.append(rs)
        val_scores.append(float(rs["final_val_metrics"]["val_loss_full"]))

        if run == 0:
            cost_metrics = benchmark_inference_cost(model)
            print(f"  Cost: {cost_metrics}")

        #final EMA weights
        qs_norm = predict_dataset(model, test_imgs, inference_batch_size=16)
        qs_all_runs.append(qs_norm)
        q50_cm = qs_norm[..., Q50:Q50+1] * MASK_SCALE
        iw_cm = (qs_norm[..., Q90] - qs_norm[..., Q10]) * MASK_SCALE
        run_metrics, _ = compute_metrics(true_cm, q50_cm, iw_cm)
        metrics_list.append(run_metrics)
        s_final = per_run_summary(test_masks, qs_norm)
        pb_per_run.append(s_final["pin_ice"])
        per_run_test_final.append(dict(run=run, seed=seed, **s_final))

        if val_scores[-1] <= np.min(val_scores):
            best_run_data = dict(q50_cm=q50_cm, qs_norm=qs_norm)

        #best raw checkpoint on the full-validation loss, for sensitivity
        model.load_weights(rs["best_path"])
        qs_b = predict_dataset(model, test_imgs, inference_batch_size=16)
        ens_best_sum += qs_b
        per_run_test_best.append(dict(run=run, seed=seed,
                                      best_epoch=rs["best_epoch"], **per_run_summary(test_masks, qs_b)))
        print(f"  run {run} test (EMA final): MAE_ice={s_final['MAE_ice']:.2f} MAE_thick={s_final['MAE_30-61cm']:.2f} "
              f"halluc={s_final['halluc_pct']:.2f}% | (best ckpt) MAE_thick={per_run_test_best[-1]['MAE_30-61cm']:.2f}")
        del qs_b, train_ds, model
        backend.clear_session()
        gc.collect()

    pd.DataFrame(per_run_test_final).to_csv(OUTDIR / "per_run_test_metrics_final_ema.csv", index=False)
    pd.DataFrame(per_run_test_best).to_csv(OUTDIR / "per_run_test_metrics_best_ckpt.csv", index=False)
    ens_best_summary = per_run_summary(test_masks, ens_best_sum / NUM_RUNS)
    del ens_best_sum
    gc.collect()

    #ensemble aggregation
    qs_runs = np.stack(qs_all_runs, axis=0)
    del qs_all_runs
    ens_qs_norm = np.mean(qs_runs, axis=0)
    ens_qs_cm = np.clip(ens_qs_norm * MASK_SCALE, 0.0, MASK_UPPER_LIMIT)
    ens_q50_cm = ens_qs_cm[..., Q50]
    ens_final_summary = per_run_summary(test_masks, ens_qs_norm)

    ala_cm = np.mean((qs_runs[..., Q90] - qs_runs[..., Q10]), axis=0) * MASK_SCALE
    epi_cm = np.std(qs_runs[..., Q50], axis=0) * MASK_SCALE
    tot_cm = np.sqrt(ala_cm**2 + epi_cm**2)
    best_run_idx = int(np.argmin(val_scores))
    best_q50_cm = np.clip(qs_runs[best_run_idx, ..., Q50] * MASK_SCALE, 0.0, MASK_UPPER_LIMIT)

    mean_metrics = {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0]}
    std_metrics = {k: float(np.std([m[k] for m in metrics_list], ddof=1)) if NUM_RUNS > 1 else 0.0 for k in metrics_list[0]}
    save_metrics(metrics_list[best_run_idx], mean_metrics, std_metrics, OUTDIR, ARCH_NAME, NUM_RUNS)

    scores_raw = compute_report_all_scores(true_cm, ens_q50_cm, ens_qs_cm, OUTDIR, label=f"{ARCH_NAME}_raw")
    diagnose_quantiles_per_bin(true_cm, ens_qs_norm, label=ARCH_NAME, diag_path=OUTDIR / "quantile_diagnostics.md")
    ens_sensitivity = ensemble_size_sensitivity(qs_runs[..., Q50])

    plot_scatter(true_cm, ens_q50_cm, OUTDIR, label=ARCH_NAME)
    plot_error_analysis(true_cm, ens_q50_cm, OUTDIR, label=ARCH_NAME)
    nom_levels, emp_cov, cal_ece = plot_quantile_coverage_curve(true_cm, ens_qs_norm, OUTDIR, label=ARCH_NAME)
    plot_interval_width_vs_error(true_cm, ens_q50_cm, ens_qs_norm, OUTDIR, label=ARCH_NAME)
    plot_per_bin_performance_bars(true_cm, ens_q50_cm, ens_qs_norm, OUTDIR, label=ARCH_NAME)
    plot_quantile_fan(true_cm, ens_qs_norm, OUTDIR, label=ARCH_NAME)
    plot_coverage_per_bin(true_cm, ens_qs_norm, OUTDIR, label=f"{ARCH_NAME}_raw")

    assert len(test_filenames) == N, "Filename count != test size; indices would misalign"
    chosen = _sample_indices_with_thick_quota(true_cm, N, total_needed=TOTAL_NEEDED, min_thick=MIN_THICK_IMGS,
                                              thick_thresh_cm=THICK_THRESH_CM, seed=42)
    plot_examples(test_imgs, true_cm, best_run_data["q50_cm"], best_run_data["qs_norm"], outdir=OUTDIR,
                  filenames=test_filenames, chosen=chosen, label=f"{ARCH_NAME}_bestrun")
    plot_uncertainty_maps(test_masks, best_q50_cm, ens_q50_cm, ala_cm, epi_cm, tot_cm, outdir=OUTDIR,
                          filenames=test_filenames, chosen=chosen, label=ARCH_NAME)

    ice_px = true_cm.flatten() > ICE_MIN_NORM * MASK_SCALE
    y_ice = true_cm.flatten()[ice_px]
    q50_ice = ens_q50_cm.flatten()[ice_px]
    qs_ice = ens_qs_cm.reshape(-1, N_QUANTILES)[ice_px]
    iw_ice = qs_ice[:, Q90] - qs_ice[:, Q10]
    pb_ens = compute_pinball_per_quantile(y_ice, qs_ice)
    r_sp = compute_interval_width_spearman(y_ice, q50_ice, qs_ice[:, Q10], qs_ice[:, Q90])
    discard_fracs, discard_rmse = compute_discard_curve(y_ice, q50_ice, iw_ice)

    halluc_results = analyse_ice_hallucination(true_cm, ens_q50_cm, test_imgs, OUTDIR, label=ARCH_NAME,
                                               plot_q50_cm=best_q50_cm, hallucination_thresh_cm=HALLUC_THRESH_CM,
                                               n_groups=10, n_per_group=N_PER_GROUP)

    print("\nRunning physical analysis")
    hightsi_metrics, hightsi_scores, hightsi_ice = compute_hightsi_baseline(test_imgs, test_masks, OUTDIR, label=ARCH_NAME)
    analyse_input_signal_vs_thickness(test_imgs, true_cm, OUTDIR, label=ARCH_NAME)
    source_rel = analyse_source_reliability_per_season(test_imgs, true_cm, season_idx, OUTDIR, label=ARCH_NAME)
    dist_results = analyse_error_vs_distance_to_edge(true_cm, ens_q50_cm, OUTDIR, label=ARCH_NAME)
    ablation_results = channel_ablation_test(ARCH_NAME, OUTDIR / f"run_{best_run_idx}" / "final_ema.weights.h5",
                                             test_imgs, test_masks, OUTDIR, label=ARCH_NAME)

    overall = dict(
        MAE=float(np.mean(np.abs(y_ice - q50_ice))), RMSE=float(np.sqrt(np.mean((y_ice - q50_ice)**2))),
        Pinball=float(np.mean(list(pb_ens.values()))), ECE=cal_ece,
        Cov80=compute_quantile_coverage(y_ice, qs_ice[:, Q10], qs_ice[:, Q90]),
        Cov50=compute_quantile_coverage(y_ice, qs_ice[:, Q25], qs_ice[:, Q75]),
        Winkler=compute_winkler_score(y_ice, qs_ice[:, Q10], qs_ice[:, Q90]),
        Spearman_IW_error=r_sp if r_sp is not None else float('nan'))

    result_bundle = dict(
        arch_name=ARCH_NAME, num_runs=NUM_RUNS, primary_weights="final EMA",
        loss=dict(background_penalty=BACKGROUND_PENALTY, thick_boost=THICK_BOOST, ratio_factor=RATIO_FACTOR),
        best_val_losses=val_scores,
        per_run_mae=[m["MAE"] for m in metrics_list], per_run_rmse=[m["RMSE"] for m in metrics_list],
        per_run_pinball=pb_per_run,
        per_run_val_final=[dict(run=r["run"], seed=r["seed"], **r["final_val_metrics"]) for r in run_summaries],
        per_run_val_best=[dict(run=r["run"], seed=r["seed"], best_epoch=r["best_epoch"], **(r["best_val_metrics"] or {}))
                          for r in run_summaries],
        per_run_test_final=per_run_test_final, per_run_test_best=per_run_test_best,
        ensemble_test_final=ens_final_summary, ensemble_test_best=ens_best_summary,
        cost_metrics=cost_metrics, overall_metrics=overall, hallucination=halluc_results,
        per_bin_metrics=scores_raw["per_bin"],
        physical_analysis=dict(hightsi_baseline=hightsi_metrics, hightsi_baseline_ice=hightsi_ice,
                               ablation=ablation_results, distance_to_edge=dist_results,
                               source_reliability={g: {s: d.get("spearman", None) for s, d in sv.items()}
                                                   for g, sv in source_rel.items()}),
        discard_curve=dict(fracs=discard_fracs, rmse=discard_rmse),
        calibration_curve=dict(levels=nom_levels, obs=emp_cov),
        ensemble_size_sensitivity=ens_sensitivity)
    with open(OUTDIR / "result_bundle.json", "w") as f:
        json.dump(result_bundle, f, indent=2, default=str)
    np.savez(OUTDIR / "arrays.npz", ens_qs_norm=ens_qs_norm, ens_q50_cm=ens_q50_cm, ala_cm=ala_cm, epi_cm=epi_cm,
             tot_cm=tot_cm, true_masks=np.asarray(test_masks))
    print("\nPredictions evaluation done")

    #CQR, calibrate on the cal subset, evaluate on the eval subset
    ens_qs_norm_cal = ens_qs_norm[cal_idx]
    ens_qs_norm_eval_raw = ens_qs_norm[eval_idx]
    q_hats, scores = compute_cqr_adjustment_per_bin(ens_qs_norm_cal, cal_masks)
    with open(OUTDIR / "cqr_q_hat.txt", "w") as f:
        f.write("# Per-bin CQR adjustments (bins by predicted q50)\n")
        for key, val in q_hats.items():
            f.write(f"q_hat_{key}cm_norm={val:.8f}  cm={val * MASK_SCALE:.4f}\n")
        f.write(f"alpha={CQR_ALPHA}\nn_cal_images={len(cal_idx)}\n")
    plot_cqr_score_distribution(scores, q_hats.get("30-61", 0.0) * MASK_SCALE, OUTDIR, label=ARCH_NAME)
    if has_bounds:
        validate_intervals_with_bounds(apply_cqr_per_bin(ens_qs_norm_cal, q_hats), cal_masks, cal_lower, cal_upper,
                                       out_dir=OUTDIR, label=f"{ARCH_NAME}_cal_set")

    ens_qs_norm_eval_adj = apply_cqr_per_bin(ens_qs_norm_eval_raw, q_hats)
    true_cm_eval = true_cm[eval_idx]
    ece_before = compute_ece_per_bin(true_cm_eval, ens_qs_norm_eval_raw)
    ece_after = compute_ece_per_bin(true_cm_eval, ens_qs_norm_eval_adj)
    ece_lines = ["# Coverage error per bin, before and after CQR (eval subset)\n",
                 f"{'Bin':<15} {'Before':>8} {'After':>8} {'Delta':>8}"]
    for key in ["overall"] + [f"{l:.0f}-{h:.0f}cm" for l, h in zip(EVAL_BINS[:-1], EVAL_BINS[1:])]:
        b, a = ece_before.get(key), ece_after.get(key)
        ece_lines.append(f"{key:<15} {'N/A':>8} {'N/A':>8} {'N/A':>8}" if b is None or a is None
                         else f"{key:<15} {b:>8.4f} {a:>8.4f} {a - b:>+8.4f}")
    with open(OUTDIR / "cqr_ece_per_bin.txt", "w") as f:
        f.write("\n".join(ece_lines) + "\n")
    before_after = plot_cqr_before_after(true_cm_eval, ens_qs_norm_eval_raw, ens_qs_norm_eval_adj, OUTDIR, label=ARCH_NAME)

    ens_qs_cm_eval_adj = np.clip(ens_qs_norm_eval_adj * MASK_SCALE, 0.0, TCU_SCALE)
    scores_cqr = compute_report_all_scores(true_cm_eval, ens_qs_cm_eval_adj[..., Q50], ens_qs_cm_eval_adj, OUTDIR,
                                           label=f"{ARCH_NAME}_cqr_calibrated")
    if has_bounds:
        validate_intervals_with_bounds(ens_qs_norm_eval_adj, test_masks[eval_idx], eval_lower, eval_upper,
                                       out_dir=OUTDIR, label=f"{ARCH_NAME}_eval_set")
    plot_coverage_per_bin(true_cm_eval, ens_qs_norm_eval_adj, OUTDIR, label=f"{ARCH_NAME}_cqr_eval")

    #seasonal evaluation, raw on the full test set, calibrated on the eval subset
    print("\n Running seasonal evaluation")
    season_scores_raw, month_scores_raw, _, _ = compute_seasonal_metrics(
        true_cm, ens_q50_cm, ens_qs_cm, season_idx, month_idx, OUTDIR, label=f"{ARCH_NAME}_seasonal_raw")
    pos_in_eval = {orig: pos for pos, orig in enumerate(eval_idx)}
    season_idx_eval = {s: np.array([pos_in_eval[i] for i in sidx if i in pos_in_eval])
                       for s, sidx in season_idx.items() if any(i in pos_in_eval for i in sidx)}
    month_idx_eval = {m: np.array([pos_in_eval[i] for i in midx if i in pos_in_eval])
                      for m, midx in month_idx.items() if any(i in pos_in_eval for i in midx)}
    _, _, season_scores_cqr, month_scores_cqr = compute_seasonal_metrics(
        true_cm_eval, ens_q50_cm[eval_idx], ens_qs_cm[eval_idx], season_idx_eval, month_idx_eval, OUTDIR,
        label=f"{ARCH_NAME}_seasonal_eval_cqr", ens_qs_cm_cal=ens_qs_cm_eval_adj)
    plot_seasonal_bias_evolution(month_scores_raw, OUTDIR, label=ARCH_NAME, month_scores_cal=month_scores_cqr)
    plot_seasonal_per_bin_bias(season_scores_raw, OUTDIR, label=ARCH_NAME)
    plot_seasonal_scatter(true_cm, ens_q50_cm, season_idx, OUTDIR, label=ARCH_NAME)
    plot_per_bin_monthly_evolution(month_scores_raw, OUTDIR, label=ARCH_NAME)

    _strip = lambda d: {k: {kk: vv for kk, vv in v.items() if kk != "per_bin"} for k, v in d.items()}
    result_bundle["seasonal"] = dict(raw_all_seasons=_strip(season_scores_raw), raw_all_months=_strip(month_scores_raw),
                                     cqr_eval_seasons=_strip(season_scores_cqr), cqr_eval_months=_strip(month_scores_cqr))
    result_bundle["cqr"] = dict(
        grouping="predicted q50 bin", q_hats_cm={k: v * MASK_SCALE for k, v in q_hats.items()}, alpha=CQR_ALPHA,
        n_cal_images=len(cal_idx), ece_before_per_bin=ece_before, ece_after_per_bin=ece_after,
        cov80_before=before_after["cov80_before"], cov80_after=before_after["cov80_after"],
        iw_before_cm=before_after["iw_before"], iw_after_cm=before_after["iw_after"],
        calibrated_overall=scores_cqr["overall"], calibrated_per_bin=scores_cqr["per_bin"])
    with open(OUTDIR / "result_bundle.json", "w") as f:
        json.dump(result_bundle, f, indent=2, default=str)
    print(f"\n[{dt.now()}] Done. Results in {OUTDIR}")


#Aggregate mode
TEST_KEY_METRICS = ["MAE_30-61cm", "Bias_30-61cm", "halluc_pct", "bMAE", "MAE_thin", "MAE_ice", "Bias_ice",
                    "pin_ice", "bPinball", "Cov80_ice", "Winkler_ice", "MAE_15-30cm", "Cov80_30-61cm"]
VAL_KEY_METRICS = ["val_MAE_thick", "val_halluc", "val_bMAE_q50", "val_MAE_thin", "val_MAE_overall",
                   "val_bias_thick", "val_cov80", "val_bPinball", "val_loss_full"]


def _paired(df_a, df_b, key):
    """Paired difference a - b over shared seeds: (mean, sd, n)"""
    a = df_a.set_index("seed")[key]
    b = df_b.set_index("seed")[key]
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).astype(float)
    return float(d.mean()), (float(d.std(ddof=1)) if len(d) > 1 else float("nan")), int(len(d))


def _within_noise(mean, sd):
    return bool(np.isfinite(sd) and abs(mean) < sd)


def aggregate_selection_and_tables(bundles):
    val = {n: pd.DataFrame(b["per_run_val_final"]) for n, b in bundles.items() if b.get("per_run_val_final")}
    if not val:
        print("No per-run validation metrics found (result bundles from an older script?)")
        return
    cost = {n: (bundles[n].get("cost_metrics") or {}) for n in val}

    #validation summary
    rows = []
    for n, df in val.items():
        row = dict(arch=n, n_runs=len(df), ms_per_image=cost[n].get("ms_per_image", np.nan),
                   n_params=cost[n].get("n_params", np.nan))
        for k in VAL_KEY_METRICS:
            if k in df:
                row[f"{k}_mean"], row[f"{k}_std"] = float(df[k].mean()), float(df[k].std(ddof=1))
        rows.append(row)
    val_df = pd.DataFrame(rows).sort_values("val_MAE_thick_mean").reset_index(drop=True)
    val_df.to_csv(RESULTS_ROOT / "selection_validation_summary.csv", index=False)

    #pre-stated selection rule
    best = val_df.iloc[0]["arch"]
    step1 = [best] + [n for n in val if n != best and _within_noise(*_paired(val[n], val[best], "val_MAE_thick")[:2])]
    h_best = min(step1, key=lambda n: val[n]["val_halluc"].mean())
    step2 = [h_best] + [n for n in step1 if n != h_best and _within_noise(*_paired(val[n], val[h_best], "val_halluc")[:2])]
    chosen = min(step2, key=lambda n: (cost[n].get("ms_per_image", np.inf), cost[n].get("n_params", np.inf)))

    lines = ["# Operational model selection (validation, final EMA weights)", "",
             f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}", "", "## Pre-stated rule", "", SELECTION_RULE_TEXT, "",
             "## Validation summary (mean +- std over seeds)", "",
             "| Arch | runs | MAE_thick | halluc (%) | bMAE | MAE_thin | bias_thick | cov80 | ms/image | params |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in val_df.iterrows():
        lines.append(f"| {r['arch']} | {int(r['n_runs'])} | {r['val_MAE_thick_mean']:.2f} +- {r['val_MAE_thick_std']:.2f} "
                     f"| {r['val_halluc_mean']*100:.2f} +- {r['val_halluc_std']*100:.2f} "
                     f"| {r['val_bMAE_q50_mean']:.2f} +- {r['val_bMAE_q50_std']:.2f} "
                     f"| {r['val_MAE_thin_mean']:.2f} +- {r['val_MAE_thin_std']:.2f} | {r['val_bias_thick_mean']:+.2f} "
                     f"| {r['val_cov80_mean']:.2f} | {r['ms_per_image']:.2f} | {r['n_params']:,.0f} |")
    lines += ["", f"## Paired differences vs lowest thick-ice MAE ({best})", "",
              "| Arch | ΔMAE_thick (mean +- sd) | within noise | Δhalluc pp (mean +- sd) |", "|---|---|---|---|"]
    for n in val:
        if n == best:
            continue
        mt, st, _ = _paired(val[n], val[best], "val_MAE_thick")
        mh, sh, _ = _paired(val[n], val[best], "val_halluc")
        lines.append(f"| {n} | {mt:+.2f} +- {st:.2f} | {'yes' if _within_noise(mt, st) else 'no'} "
                     f"| {mh*100:+.2f} +- {sh*100:.2f} |")
    lines += ["", "## Outcome", "", f"- Step 1 (thick-ice MAE equivalent to {best}): {step1}",
              f"- Step 2 (hallucination equivalent to {h_best}): {step2}",
              f"- **Selected operational architecture: {chosen}** (lowest inference time among step-2 set)"]
    with open(RESULTS_ROOT / "selection_report.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    for tag, key in [("final_ema", "per_run_test_final"), ("best_ckpt", "per_run_test_best")]:
        dfs = {n: pd.DataFrame(b[key]) for n, b in bundles.items() if b.get(key)}
        if not dfs:
            continue
        summ = []
        for n, df in dfs.items():
            row = dict(arch=n)
            for k in TEST_KEY_METRICS:
                if k in df:
                    row[f"{k}_mean"], row[f"{k}_std"] = float(df[k].mean()), float(df[k].std(ddof=1))
            ens = bundles[n].get("ensemble_test_final" if tag == "final_ema" else "ensemble_test_best") or {}
            for k in TEST_KEY_METRICS:
                if k in ens:
                    row[f"ensemble_{k}"] = ens[k]
            summ.append(row)
        pd.DataFrame(summ).sort_values(f"{TEST_KEY_METRICS[0]}_mean").to_csv(
            RESULTS_ROOT / f"test_summary_{tag}.csv", index=False)
        if REFERENCE_ARCH in dfs:
            diffs = []
            for n, df in dfs.items():
                if n == REFERENCE_ARCH:
                    continue
                row = dict(arch=n, reference=REFERENCE_ARCH)
                for k in TEST_KEY_METRICS:
                    if k in df and k in dfs[REFERENCE_ARCH]:
                        m, s, c = _paired(df, dfs[REFERENCE_ARCH], k)
                        row[f"{k}_diff_mean"], row[f"{k}_diff_sd"], row["n_pairs"] = m, s, c
                diffs.append(row)
            pd.DataFrame(diffs).to_csv(RESULTS_ROOT / f"test_paired_diff_vs_{REFERENCE_ARCH}_{tag}.csv", index=False)
    print(f"\nSelection and comparison tables written to {RESULTS_ROOT}")


def run_aggregate_mode():
    bundles = {}
    for sub in sorted(RESULTS_ROOT.iterdir()):
        rb = sub / "result_bundle.json"
        if rb.exists():
            with open(rb) as f:
                bundles[sub.name] = json.load(f)
    if not bundles:
        print("No result_bundle.json found under", RESULTS_ROOT)
        return

    aggregate_selection_and_tables(bundles)

    rows = []
    for name, b in bundles.items():
        row = {"arch_name": name, **b["overall_metrics"]}
        if b.get("cost_metrics"):
            row.update({f"cost_{k}": v for k, v in b["cost_metrics"].items()})
        h_ice = b.get("physical_analysis", {}).get("hightsi_baseline_ice", {})
        row["hightsi_MAE_ice"] = h_ice.get("MAE_ice", np.nan)
        row["hightsi_delta_MAE_ice"] = h_ice.get("MAE_ice", np.nan) - row["MAE"]
        row["halluc_rate_pct"] = b.get("hallucination", {}).get("halluc_rate_pct", np.nan)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_ROOT / "architecture_comparison_ensemble_summary.csv", index=False)
    print(df[["arch_name", "MAE", "hightsi_delta_MAE_ice", "halluc_rate_pct"]].to_string(index=False))

    fig, ax = plt.subplots(figsize=(7, 6))
    for name, b in bundles.items():
        dc = b["discard_curve"]
        ax.plot(np.array(dc["fracs"], float), np.array(dc["rmse"], float), marker="o", ms=3, label=name)
    ax.set_xlabel("Fraction discarded (widest intervals)")
    ax.set_ylabel("RMSE (cm)")
    ax.set_title("Sparsification curves")
    ax.legend(fontsize=8)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_ROOT / "compare_discard_curve.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Ideal")
    for name, b in bundles.items():
        cc = b["calibration_curve"]
        ax.plot(cc["levels"], cc["obs"], marker="o", ms=2, lw=1.5, label=name)
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Empirical coverage")
    ax.set_title("Quantile coverage curves (raw)")
    ax.legend(fontsize=8)
    ax.set_xlim(0, 0.85)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(RESULTS_ROOT / "compare_coverage_curve.png", dpi=150)
    plt.close()

    bin_names = list(next(iter(bundles.values()))["per_bin_metrics"].keys())
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(bin_names))
    width = 0.8 / max(len(bundles), 1)
    for i, (name, b) in enumerate(bundles.items()):
        axes[0].bar(x + i * width, [b["per_bin_metrics"].get(bn, {}).get("MAE", np.nan) for bn in bin_names], width, label=name)
        axes[1].bar(x + i * width, [b["per_bin_metrics"].get(bn, {}).get("Bias", np.nan) for bn in bin_names], width, label=name)
    for ax, title in zip(axes, ["Ensemble MAE per bin (cm)", "Ensemble bias per bin (cm)"]):
        ax.set_xticks(x + width * len(bundles) / 2)
        ax.set_xticklabels(bin_names, rotation=15)
        ax.set_title(title)
        ax.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(RESULTS_ROOT / "compare_per_bin_metrics.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 7))
    for name, b in bundles.items():
        if b.get("cost_metrics"):
            ens = b.get("ensemble_test_final", {})
            ax.scatter(b["cost_metrics"]["ms_per_image"], ens.get("MAE_30-61cm", np.nan), s=80, edgecolor="black")
            ax.annotate(name, (b["cost_metrics"]["ms_per_image"], ens.get("MAE_30-61cm", np.nan)), fontsize=8,
                        xytext=(6, 6), textcoords="offset points")
    ax.set_xlabel("Inference (ms/image)")
    ax.set_ylabel("Ensemble thick-ice MAE (cm), test")
    ax.set_title("Accuracy vs cost")
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_ROOT / "compare_cost_vs_accuracy.png", dpi=150)
    plt.close()

    print(f"\nAggregate results saved to {RESULTS_ROOT}")


if __name__ == "__main__":
    print(f"Starting: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if args.mode == "train":
        run_train_mode()
    else:
        run_aggregate_mode()
