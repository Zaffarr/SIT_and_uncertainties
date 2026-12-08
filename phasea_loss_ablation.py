"""Loss-function ablation pipeline (Sea Ice Thickness, quantile regression)

Protocol, identical for every loss config:
  - Fixed number of epochs and a fixed cosine LR decay (no EarlyStopping, no ReduceLROnPlateau).
  - Neutral checkpoint metric (--monitor, default val_bPinball)
  - Three weight sets are saved per run:
      best.weights.h5: raw weights at the epoch with the lowest monitor (val_bPinball)
      final.weights.h5: EMA of the weights over training (momentum 0.99943  5-epoch window at 350 steps/epoch),
                            taken at the end of training; the EMA is also validated once at the end
      last_raw.weights.h5: raw weights of the last epoch
    --eval_weights selects which are evaluated on test (default: final).

Loss configs (--loss):
  A0: pinball, uniform weights (no background term)
  A: pinball + background, uniform weights
  B: pinball + background, per-value weights
  C: pinball + background, per-value weights, t_ramp boost
  D: pinball + background, per-value weights, underprediction penalty
  E: pinball + background, per-value weights, t_ramp boost, underprediction penalty (full loss)
  F: pinball + background, uniform weights, t_ramp boost, underprediction penalty (E without per-value weights)
  G: GPL + background

Modes (--mode):
  train: train --num_runs seeds for one config, then evaluate on test
  eval: evaluate already-trained weights of any config (no training)
  aggregate: collect per-run test metrics of every config under --results_root into one ablation table
"""

import gc
import json
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import backend
from tensorflow.keras.optimizers import Adam
from pathlib import Path
from datetime import datetime as dt

from SIT_and_uncertainties.config import (IMG_FULL, N_QUANTILES, EPOCHS, STEPS_PER_EPOCH, BATCH_SIZE, LR_INIT, LR_MIN, GRAD_CLIP,
                              OVERSAMPLE_ALPHA, QUANTILES, Q10, Q50, Q90, MASK_SCALE, MASK_UPPER_LIMIT, SMOOTHING,
                              VAL_ID_MIN, VAL_ID_MAX, MONITOR_BINS, MONITOR_MIN_PX, HALLUC_THRESH_CM, run_seed)
from SIT_and_uncertainties.data import cache_tfrecord_to_nvme, build_full_image_dataset, split_train_val
from SIT_and_uncertainties.losses import (LOSS_CONFIGS, get_or_compute_pixel_counts, build_per_value_weight_table,
                              make_quantile_loss, build_gpl_tables, make_gpl_quantile_loss)
from SIT_and_uncertainties.models import build_model, predict_dataset
from SIT_and_uncertainties.training import EMAValidation, make_lr_schedule, setup_gpu
from SIT_and_uncertainties.metrics import compute_metrics, per_run_summary, compute_report_all_scores, diagnose_quantiles_per_bin
from SIT_and_uncertainties.analysis import analyse_ice_hallucination
from SIT_and_uncertainties.plots import (plot_training_curves, plot_examples, plot_uncertainty_maps,
                             _sample_indices_with_thick_quota, TOTAL_NEEDED, N_PER_GROUP, MIN_THICK_IMGS,
                             THICK_THRESH_CM)


DEFAULT_RESULTS_ROOT = ("/home/SIT/ablation") 

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["train", "eval", "aggregate"], required=True)
parser.add_argument("--loss", choices=list(LOSS_CONFIGS), default=None)
parser.add_argument("--arch_name", default="cnn_unet_single")
parser.add_argument("--num_runs", type=int, default=3)
parser.add_argument("--train_tfrecord", default=None)
parser.add_argument("--test_tfrecord", default=None)
parser.add_argument("--test_bounds_tfrecord", default=None)
parser.add_argument("--nvme_dir", default=None)
parser.add_argument("--results_root", default=DEFAULT_RESULTS_ROOT)
parser.add_argument("--tag", default="")
parser.add_argument("--eval_weights", choices=["best", "final", "last_raw", "both", "all"], default="final",
                    help="both = best + final(EMA); all = best + final(EMA) + last_raw")
parser.add_argument("--ema_momentum", type=float, default=0.99943,
                    help="EMA momentum for final weights; 1/(1-m) steps ~ 1754 steps  5 epochs at 350 steps/epoch")
parser.add_argument("--bg", type=float, default=0.5, help="background penalty")
parser.add_argument("--tb", type=float, default=3.0, help="thick boost")
parser.add_argument("--rf", type=float, default=5.0, help="ratio factor (underprediction weight)")
parser.add_argument("--beta", type=float, default=0.75, help="GPL: inverse-frequency tempering exponent (0=none, 1=full)")
parser.add_argument("--w_floor", type=float, default=0.05, help="GPL: minimum threshold weight (>0 keeps quantiles nominal)")
parser.add_argument("--w_cap", type=float, default=30.0, help="GPL: maximum threshold weight")
parser.add_argument("--skip_plots", action="store_true", help="skip the example/uncertainty/hallucination plots")
parser.add_argument("--monitor", choices=["val_bPinball", "val_pin_ice", "val_pin_thick"], default="val_bPinball")
args = parser.parse_args()

if args.mode in ("train", "eval"):
    if args.loss is None:
        parser.error("--loss is required for train/eval")
    if args.test_tfrecord is None or args.nvme_dir is None:
        parser.error("--test_tfrecord and --nvme_dir are required for train/eval")
    if args.mode == "train" and args.train_tfrecord is None:
        parser.error("--train_tfrecord is required for train")

RESULTS_ROOT = Path(args.results_root)
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
NUM_RUNS = args.num_runs


if args.mode in ("train", "eval"):
    LOSS_NAME   = args.loss
    CONFIG_NAME = f"Loss{LOSS_NAME}" + (f"_{args.tag}" if args.tag else "")
    ARCH_NAME   = args.arch_name
    OUTDIR      = RESULTS_ROOT / CONFIG_NAME / ARCH_NAME
    OUTDIR.mkdir(parents=True, exist_ok=True)
    TRAIN_FILE  = Path(args.train_tfrecord) if args.train_tfrecord else None
    TEST_FILE   = Path(args.test_tfrecord)
    TEST_BOUNDS_FILE = Path(args.test_bounds_tfrecord) if args.test_bounds_tfrecord else None
    NVME_DIR    = Path(args.nvme_dir)
    COUNTS_CACHE_DIR = NVME_DIR / "counts_cache_dir"
    COUNTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    setup_gpu()

#Loss hyperparameters (CLI-overridable)
BACKGROUND_PENALTY = args.bg
THICK_BOOST = args.tb
RATIO_FACTOR = args.rf
GPL_BETA = args.beta
GPL_W_FLOOR = args.w_floor
GPL_W_CAP = args.w_cap
GPL_W_TAB = None    #threshold weights w(z), (from counts)
GPL_V_TAB = None    #V[k] = integral of w from 0 to k

MONITOR = args.monitor  #checkpoint selection metric (default val_bPinball)
EMA_MOMENTUM = args.ema_momentum  #EMA of trainable weights

PER_VALUE_WEIGHT_TABLE = None



def plot_run_curves(hist, best_epoch, run_dir, run_idx, final_metrics):
    panels = [("train_loss", "Train loss (config-specific)"), (MONITOR, f"{MONITOR} (cm), SELECTION"),
              ("val_bPinball", "Val balanced pinball (cm)"), ("val_pin_ice", "Val pinball, ice (cm)"),
              ("val_pin_thick", "Val pinball, thick (cm)"), ("val_MAE_thick", "Val MAE thick (cm)"),
              ("val_bias_thick", "Val bias thick (cm)"), ("val_MAE_thin", "Val MAE thin (cm)"),
              ("val_cov80", "Val coverage 80%"), ("val_halluc", "Val hallucination rate"),
              ("val_IW_cm", "Val interval width (cm)"), ("lr", "Learning rate")]
    plot_training_curves(hist, best_epoch, run_dir, f"Run {run_idx} [{CONFIG_NAME}] best epoch={best_epoch}",
                         final_metrics=final_metrics, panels=panels)


def train_one_run(train_ds, val_imgs, val_masks, run_dir, run_idx, seed):
    run_dir.mkdir(parents=True, exist_ok=True)
    for p in ["val_log.txt"]:
        (run_dir / p).unlink(missing_ok=True)

    model = build_model(ARCH_NAME)
    if run_idx == 0:
        model.summary(line_length=100)
    flags = LOSS_CONFIGS[LOSS_NAME]
    if flags.get("gpl", False):
        loss_fn = make_gpl_quantile_loss(GPL_W_TAB, GPL_V_TAB, use_bg=flags["use_bg"],
                                         background_penalty=BACKGROUND_PENALTY)
    else:
        loss_fn = make_quantile_loss(**flags, weight_table=PER_VALUE_WEIGHT_TABLE,
                                     background_penalty=BACKGROUND_PENALTY, thick_boost=THICK_BOOST,
                                     ratio_factor=RATIO_FACTOR)
    lr_schedule = make_lr_schedule()
    model.compile(optimizer=Adam(learning_rate=lr_schedule, clipnorm=GRAD_CLIP), loss=loss_fn)

    cb = EMAValidation(val_imgs, val_masks, log_path=run_dir / "val_log.txt", ema_momentum=EMA_MOMENTUM,
                       lr_schedule=lr_schedule, monitor=MONITOR, best_path=run_dir / "best.weights.h5",
                       final_path=run_dir / "final.weights.h5", last_raw_path=run_dir / "last_raw.weights.h5",
                       tag=f"ValCkpt:{MONITOR}")
    model.fit(train_ds, epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, callbacks=[cb], verbose=2)

    pd.DataFrame(cb.history).to_csv(run_dir / "epoch_metrics.csv", index=False)
    final = dict(epoch=cb.final_epoch, **cb.final_metrics)
    plot_run_curves(cb.history, cb.best_epoch, run_dir, run_idx, final)

    best, last_raw = cb.history[cb.best_epoch - 1], cb.history[-1]
    #weight types: best, final, last_raw
    summary = dict(run=run_idx, seed=seed, monitor=MONITOR, ema_momentum=EMA_MOMENTUM,
                   best_epoch=int(cb.best_epoch), final_epoch=int(final["epoch"]), last_raw_epoch=int(last_raw["epoch"]),
                   best_val_monitor=float(best[MONITOR]), final_val_monitor=float(final[MONITOR]),
                   last_raw_val_monitor=float(last_raw[MONITOR]),
                   best_val_pin_ice=float(best["val_pin_ice"]), final_val_pin_ice=float(final["val_pin_ice"]),
                   last_raw_val_pin_ice=float(last_raw["val_pin_ice"]),
                   best_metrics=best, final_metrics=final, last_raw_metrics=last_raw)
    with open(run_dir / "run_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Run {run_idx}: best {MONITOR}={best[MONITOR]:.4f} (raw, ep {cb.best_epoch}) | "
          f"final EMA {MONITOR}={final[MONITOR]:.4f} | last raw {MONITOR}={last_raw[MONITOR]:.4f} (ep {last_raw['epoch']})")
    del model
    return summary

def write_config_json():
    cfg = dict(config=CONFIG_NAME, loss=LOSS_NAME, flags=LOSS_CONFIGS[LOSS_NAME],
               gpl=bool(LOSS_CONFIGS[LOSS_NAME].get("gpl", False)), gpl_beta=GPL_BETA, gpl_w_floor=GPL_W_FLOOR,
               gpl_w_cap=GPL_W_CAP, background_penalty=BACKGROUND_PENALTY, thick_boost=THICK_BOOST, ratio_factor=RATIO_FACTOR,
               smoothing=SMOOTHING, arch=ARCH_NAME, num_runs=NUM_RUNS, seeds=[run_seed(r) for r in range(NUM_RUNS)],
               epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, batch_size=BATCH_SIZE, lr_init=LR_INIT, lr_min=LR_MIN,
               lr_schedule="cosine", grad_clip=GRAD_CLIP, oversample_alpha=OVERSAMPLE_ALPHA, quantiles=QUANTILES,
               val_id_range=[VAL_ID_MIN, VAL_ID_MAX], monitor=MONITOR, monitor_bins=list(MONITOR_BINS),
               monitor_min_px=MONITOR_MIN_PX, final_weights="EMA of trainable weights", ema_momentum=EMA_MOMENTUM,
               ema_window_epochs=round(1.0 / (1.0 - EMA_MOMENTUM) / STEPS_PER_EPOCH, 2),
               halluc_thresh_cm=HALLUC_THRESH_CM, date=dt.now().strftime("%Y-%m-%d %H:%M:%S"))
    with open(OUTDIR / "config.json", "w") as f:
        json.dump(cfg, f, indent=2)


def save_metrics(single_metrics, mean_metrics, std_metrics, results_dir, label, num_runs, weight_type, best_run_idx):
    path = results_dir / f"report_{label}_{dt.now().strftime('%Y%m%d_%H%M%S')}.md"
    lines = [f"# Evaluation report, {label} (quantile regression)\n",
             f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
             f"Config: {CONFIG_NAME}  flags={LOSS_CONFIGS[LOSS_NAME]}",
             f"Background penalty={BACKGROUND_PENALTY}, thick boost={THICK_BOOST}, ratio factor={RATIO_FACTOR}",
             f"beta={GPL_BETA}, w_floor={GPL_W_FLOOR}, w_cap={GPL_W_CAP}",
             f"Weights evaluated: {weight_type}; schedule: cosine {LR_INIT}->{LR_MIN} over {EPOCHS} epochs",
             f"\n## Single best run (run {best_run_idx}, lowest validation {MONITOR})\n"]
    lines += [f"  {k}: {v:.3f}" for k, v in single_metrics.items()]
    lines += [f"\n## Mean +- std over {num_runs} runs\n"]
    lines += [f"  {k}: {mean_metrics[k]:.3f} +- {std_metrics[k]:.3f}" for k in mean_metrics]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Report saved: {path}")


#Evaluation on test (per weight type: best / final)
def evaluate_weight_type(weight_type, test_imgs, test_masks, test_filenames, skip_plots=False):
    out = OUTDIR / f"eval_{weight_type}"
    out.mkdir(parents=True, exist_ok=True)
    label = f"{ARCH_NAME}_{CONFIG_NAME}_{weight_type}"
    print(f"\n===== Evaluating {weight_type} weights -> {out} =====")

    N = len(test_imgs)
    true_cm = np.asarray(test_masks, dtype=np.float32) * MASK_SCALE   # (N,H,W,1) cm
    qs_runs = np.empty((NUM_RUNS, N, *IMG_FULL, N_QUANTILES), dtype=np.float32)
    sel_scores, metrics_list, rows = [], [], []

    for run in range(NUM_RUNS):
        run_dir = OUTDIR / f"run_{run}"
        with open(run_dir / "run_summary.json") as f:
            rs = json.load(f)
        if f"{weight_type}_val_pin_ice" not in rs:
            raise KeyError(f"run {run}: run_summary.json has no '{weight_type}' entries, was this run trained with "
                           f" Retrain, or evaluate only best/final/raw/both/all.")
        sel_scores.append(rs.get(f"{weight_type}_val_monitor", rs.get(f"{weight_type}_val_pin_ice")))
        if rs.get("monitor", "val_pin_ice") != MONITOR:
            print(f"  WARNING: run {run} was trained with monitor={rs.get('monitor', 'val_pin_ice')}, "
                  f"current --monitor={MONITOR}; best.weights.h5 reflects the training-time monitor")

        backend.clear_session()
        gc.collect()
        model = build_model(ARCH_NAME)
        model.load_weights(str(run_dir / f"{weight_type}.weights.h5"))
        qs_runs[run] = predict_dataset(model, test_imgs)
        del model

        q50_cm = qs_runs[run, ..., Q50:Q50 + 1] * MASK_SCALE
        iw_cm  = (qs_runs[run, ..., Q90] - qs_runs[run, ..., Q10]) * MASK_SCALE
        run_metrics, _ = compute_metrics(true_cm, q50_cm, iw_cm)
        del q50_cm, iw_cm
        metrics_list.append(run_metrics)
        ice_metrics = per_run_summary(test_masks, qs_runs[run])
        rows.append(dict(run=run, seed=rs["seed"], epoch=rs[f"{weight_type}_epoch"], val_monitor=sel_scores[-1],
                         val_pin_ice_valset=rs[f"{weight_type}_val_pin_ice"],
                         **ice_metrics, **{f"allpx_{k}": v for k, v in run_metrics.items()}))
        print(f"  run {run}: test pin_ice={ice_metrics['pin_ice']:.3f}  MAE_ice={ice_metrics['MAE_ice']:.3f}  "
              f"MAE_thick={ice_metrics.get('MAE_30-61cm', float('nan')):.3f}  halluc={ice_metrics['halluc_pct']:.3f}%")

    df = pd.DataFrame(rows)
    df.to_csv(out / "per_run_metrics.csv", index=False)
    df.drop(columns=["run", "seed"]).agg(["mean", "std"]).T.to_csv(out / "per_run_mean_std.csv")

    best_run_idx = int(np.nanargmin(sel_scores))
    mean_metrics = {k: float(np.mean([m[k] for m in metrics_list])) for k in metrics_list[0]}
    std_metrics  = {k: float(np.std([m[k] for m in metrics_list], ddof=1)) if NUM_RUNS > 1 else 0.0 for k in metrics_list[0]}
    save_metrics(metrics_list[best_run_idx], mean_metrics, std_metrics, out, label, NUM_RUNS, weight_type, best_run_idx)

    #ensemble (mean of quantiles over runs), clipped
    ens_qs_cm = qs_runs.mean(axis=0)
    ens_qs_cm *= MASK_SCALE
    np.clip(ens_qs_cm, 0.0, MASK_UPPER_LIMIT, out=ens_qs_cm)
    ens_qs_norm = ens_qs_cm / MASK_SCALE
    ens_q50_cm  = ens_qs_cm[..., Q50]

    ens_summary = per_run_summary(test_masks, ens_qs_norm)
    with open(out / "ensemble_metrics.json", "w") as f:
        json.dump(ens_summary, f, indent=2)
    compute_report_all_scores(true_cm, ens_q50_cm, ens_qs_cm, out, label=f"{label}_ensemble")
    diagnose_quantiles_per_bin(true_cm, ens_qs_norm, label=label, diag_path=out / "quantile_diagnostics.md")

    #uncertainty decomposition
    ala_cm = np.mean((qs_runs[..., Q90] - qs_runs[..., Q10]), axis=0) * MASK_SCALE
    epi_cm = np.std(qs_runs[..., Q50], axis=0) * MASK_SCALE
    tot_cm = np.sqrt(ala_cm ** 2 + epi_cm ** 2)
    best_q50_cm = np.clip(qs_runs[best_run_idx, ..., Q50] * MASK_SCALE, 0.0, MASK_UPPER_LIMIT)

    halluc = analyse_ice_hallucination(true_cm, ens_q50_cm, test_imgs, out, label=f"{label}_ensemble",
                                       hallucination_thresh_cm=HALLUC_THRESH_CM, n_groups=10,
                                       n_per_group=N_PER_GROUP, make_plots=not skip_plots)
    with open(out / "ensemble_hallucination.json", "w") as f:
        json.dump(halluc, f, indent=2)

    if not skip_plots:
        chosen = _sample_indices_with_thick_quota(true_cm, N, total_needed=TOTAL_NEEDED, min_thick=MIN_THICK_IMGS,
                                                  thick_thresh_cm=THICK_THRESH_CM, seed=42)
        plot_examples(test_imgs, true_cm, best_q50_cm[..., np.newaxis], qs_runs[best_run_idx], out,
                      filenames=test_filenames, chosen=chosen, label=f"{label}_bestrun")
        plot_uncertainty_maps(test_masks, best_q50_cm, ens_q50_cm, ala_cm, epi_cm, tot_cm, out,
                              filenames=test_filenames, chosen=chosen, label=label)

    del qs_runs, ens_qs_cm, ens_qs_norm, ala_cm, epi_cm, tot_cm
    gc.collect()


#Modes
def load_test_data():
    test_imgs, test_masks, test_filenames = cache_tfrecord_to_nvme(TEST_FILE, NVME_DIR, "test")
    return test_imgs, test_masks, test_filenames


def run_train_mode():
    global PER_VALUE_WEIGHT_TABLE, GPL_W_TAB, GPL_V_TAB
    print(f"[{dt.now()}] Loss ablation | config={CONFIG_NAME} flags={LOSS_CONFIGS[LOSS_NAME]} | arch={ARCH_NAME} | "
          f"runs={NUM_RUNS} | bg={BACKGROUND_PENALTY} tb={THICK_BOOST} rf={RATIO_FACTOR} "
          f"beta={GPL_BETA} w_floor={GPL_W_FLOOR} w_cap={GPL_W_CAP}")
    write_config_json()

    train_all_imgs, train_all_masks, train_filenames = cache_tfrecord_to_nvme(TRAIN_FILE, NVME_DIR, "train")
    tr_imgs, tr_masks, val_imgs, val_masks = split_train_val(train_all_imgs, train_all_masks, train_filenames)
    print(f"  Train: {len(tr_imgs)}  Val: {len(val_imgs)}  (val ID range [{VAL_ID_MIN},{VAL_ID_MAX}])")

    #weight table
    pixel_counts = get_or_compute_pixel_counts(tr_masks, TRAIN_FILE, COUNTS_CACHE_DIR, tag="train_only")
    PER_VALUE_WEIGHT_TABLE = build_per_value_weight_table(pixel_counts)
    if LOSS_CONFIGS[LOSS_NAME].get("gpl", False):
        GPL_W_TAB, GPL_V_TAB = build_gpl_tables(pixel_counts, thick_boost=THICK_BOOST, beta=GPL_BETA,
                                                w_floor=GPL_W_FLOOR, w_cap=GPL_W_CAP)

    tr_imgs_tf  = tf.constant(tr_imgs)
    tr_masks_tf = tf.constant(tr_masks)

    for run in range(NUM_RUNS):
        seed = run_seed(run)
        print(f"\n=== {CONFIG_NAME} RUN {run} (seed {seed}) ===")
        backend.clear_session()
        gc.collect()
        tf.keras.utils.set_random_seed(seed) 
        train_ds = build_full_image_dataset(tr_imgs_tf, tr_masks_tf, masks_np_for_weights=tr_masks, seed=seed)
        train_one_run(train_ds, val_imgs, val_masks, OUTDIR / f"run_{run}", run, seed)
        del train_ds

    del tr_imgs_tf, tr_masks_tf, tr_imgs, tr_masks, val_imgs, val_masks
    backend.clear_session()
    gc.collect()
    run_eval_mode()


def run_eval_mode():
    test_imgs, test_masks, test_filenames = load_test_data()
    print(f"  Test: {len(test_imgs)} images")
    types = {"both": ["best", "final"], "all": ["best", "final", "last_raw"]}.get(args.eval_weights, [args.eval_weights])
    for wt in types:
        evaluate_weight_type(wt, test_imgs, test_masks, test_filenames, skip_plots=args.skip_plots)


KEY_METRICS = ["pin_ice", "MAE_ice", "Bias_ice", "Cov80_ice", "Winkler_ice", "halluc_pct",
               "MAE_2-5cm", "MAE_5-15cm", "MAE_15-30cm", "MAE_30-61cm", "Bias_30-61cm", "Cov80_30-61cm"]


def run_aggregate_mode_combined():
    """Collect every config's per-run test metrics into one table: mean +- std over seeds, plus paired
    per-seed differences relative to the full loss (LossE) for the key metrics"""
    frames = []
    for csv in sorted(RESULTS_ROOT.glob("Loss*/*/eval_*/per_run_metrics.csv")):
        df = pd.read_csv(csv)
        df.insert(0, "weights", csv.parent.name.replace("eval_", ""))
        df.insert(0, "arch", csv.parent.parent.name)
        df.insert(0, "config", csv.parent.parent.parent.name)
        frames.append(df)
    if not frames:
        print(f"No per_run_metrics.csv found under {RESULTS_ROOT}")
        return
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(RESULTS_ROOT / "ablation_all_runs.csv", index=False)

    keys = ["weights", "arch", "config"]
    metric_cols = [c for c in all_df.columns if c not in keys + ["run", "seed"]]
    g = all_df.groupby(keys)[metric_cols]
    mean, std = g.mean(), g.std(ddof=1)
    mean.to_csv(RESULTS_ROOT / "ablation_mean.csv")
    std.to_csv(RESULTS_ROOT / "ablation_std.csv")
    km = [c for c in KEY_METRICS if c in mean.columns]
    pretty = mean[km].round(3).astype(str) + " +- " + std[km].round(3).astype(str)
    pretty.to_csv(RESULTS_ROOT / "ablation_summary_key_metrics.csv")
    print(pretty.to_string())

    # paired differences vs LossE (same seed index -> same init and sample order)
    ref_name = "LossE"
    diffs = []
    for (w, a), sub in all_df.groupby(["weights", "arch"]):
        ref = sub[sub["config"] == ref_name].set_index("run")
        if ref.empty:
            continue
        for cfg, s in sub.groupby("config"):
            if cfg == ref_name:
                continue
            s = s.set_index("run")
            common = s.index.intersection(ref.index)
            d = s.loc[common, km] - ref.loc[common, km]
            diffs.append(pd.DataFrame({"weights": w, "arch": a, "config": cfg, "n_pairs": len(common),
                                       **{f"{k}_diff_mean": [d[k].mean()] for k in km},
                                       **{f"{k}_diff_std": [d[k].std(ddof=1)] for k in km}}))
    if diffs:
        pd.concat(diffs, ignore_index=True).to_csv(RESULTS_ROOT / f"ablation_paired_diff_vs_{ref_name}.csv", index=False)
    print(f"\nAggregate tables written to {RESULTS_ROOT}")


if __name__ == "__main__":
    print(f"Starting: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if args.mode == "train":
        run_train_mode()
    elif args.mode == "eval":
        run_eval_mode()
    else:
        run_aggregate_mode_combined()
    print(f"Finished: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}")
