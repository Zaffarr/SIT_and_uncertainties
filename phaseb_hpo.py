"""Loss-hyperparameter optimisation (HPO) for loss E (sea-ice thickness, quantile regression).

Modes
  --mode hpo : multi-objective TPE search over (background_penalty, thick_boost, ratio_factor)
  --mode confirm : multi-seed confirmation of manually chosen trials (only if the pre-stated rule selects nothing).

Protocol (identical to the loss-ablation protocol; every trial and every confirmation run)
  - cnn_unet_single, head bias init -2.46, deterministic tf.data pipeline, per-value weight table from training
    split only, loss E = make_quantile_loss(use_weights, use_boost, use_under, use_bg) exactly as in the ablation.
  - 40 epochs, cosine learning-rate decay 3e-5 -> 1e-7, no early stopping, no ReduceLROnPlateau.
  - EMA of the trainable weights (momentum 0.99943, ~ 5-epoch window); the EMA weights at the end of training are
    evaluated once on the full validation set and those values are the trial's objectives. The validation set is
    also evaluated every epoch for diagnostics only.
  - Same training seed (42) for all trials.
  - Objectives (all minimised, validation, final EMA weights):
        1. balanced MAE of q50 over thickness bins (val_bMAE_q50)
        2. MAE of q50 in the thick-ice bin (30-61.1 cm) (val_MAE_thick)
        3. hallucination rate: q50 >= 2 cm on no-ice pixels (y <= 1 cm: open water AND land)   (val_halluc)

Selection rule (fixed before running; no fallback)
  1. Keep Pareto trials with val_halluc <= HPO_HALLUC_MAX and thin-ice MAE (2-15 cm) <= (1 + HPO_THIN_MAE_TOL) x the
     best thin-ice MAE of all completed trials.
  2. Rank by objective 2 (thick-ice MAE); take the top HPO_N_CANDIDATES.
  3. Confirm with seeds HPO_CONFIRM_SEEDS (paired with ablation runs 1-2). Recommend the lowest MEAN thick-ice MAE
     among candidates whose MEAN metrics satisfy step 1. Tie-break: if the gap to the runner-up is smaller than the
     larger of their seed standard deviations, choose the lower mean hallucination; if that difference is also
     within seed noise, choose the smaller ratio_factor, provided that no candidate has a lower hallucination on every
     shared seed; otherwise choose that candidate. The seed-by-seed check is done manually from confirm_trial_<n>_per_seed.csv.
"""

import gc
import json
import pickle
import hashlib
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
import optuna
from tensorflow.keras import backend
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import TerminateOnNaN
from pathlib import Path
from datetime import datetime as dt

from SIT_and_uncertainties.config import (EPOCHS, STEPS_PER_EPOCH, LR_INIT, LR_MIN, GRAD_CLIP, EMA_MOMENTUM, MASK_SCALE,
                              HEAD_BIAS_INIT, MONITOR_BINS, MONITOR_MIN_PX, THIN_RANGE_CM, HALLUC_THRESH_CM)
from SIT_and_uncertainties.data import cache_tfrecord_to_nvme, build_full_image_dataset, split_train_val
from SIT_and_uncertainties.losses import LOSS_CONFIGS, get_or_compute_pixel_counts, build_per_value_weight_table, make_quantile_loss
from SIT_and_uncertainties.models import build_model
from SIT_and_uncertainties.training import EMAValidation, make_lr_schedule, setup_gpu

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["hpo", "confirm"], required=True)
parser.add_argument("--arch_name", default="cnn_unet_single")
parser.add_argument("--train_tfrecord", required=True)
parser.add_argument("--nvme_dir", required=True)
args = parser.parse_args()

RESULTS_ROOT = Path("/home/SIT/hpo")
RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

ARCH_NAME = args.arch_name
TRAIN_FILE = Path(args.train_tfrecord)
NVME_DIR = Path(args.nvme_dir)
HPO_LOG_DIR = RESULTS_ROOT / "hpo_trials"
HPO_LOG_DIR.mkdir(parents=True, exist_ok=True)
COUNTS_CACHE_DIR = RESULTS_ROOT / "counts_cache_dir" 
COUNTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

setup_gpu()

LOSS_E_FLAGS = LOSS_CONFIGS["E"]

#HPO budget
N_TRIALS = 45  #10 random startup + 35 guided; confirmation runs are extra (6)
N_STARTUP = 10
HPO_TRAIN_SEED = 42  # = ablation run 0

#selection rule
HPO_HALLUC_MAX = 0.15
HPO_THIN_MAE_TOL = 0.30 #thin-ice MAE at most 30 % above the best trial's thin-ice MAE
HPO_N_CANDIDATES = 3
HPO_CONFIRM_SEEDS = [59, 76]  # = ablation runs 1 and 2 (run_seed = run*17 + 42)

#manual confirmation
MANUAL_CANDIDATES = []
MANUAL_PARAM_CHECK = {}   #optional {trial: (bg, tb, rf)} (3 decimals)
MANUAL_SELECTION_RULE = "" #required for --mode confirm

CONFIRM_KEYS = ["val_bMAE_q50", "val_MAE_thick", "val_halluc", "val_MAE_thin",
                "val_MAE_overall", "val_bias_thick", "val_cov80", "val_bPinball"]
SELECTION_TAG = "ema_final_40ep_cosine"   #written into logs/CSVs


# HPO
def load_hpo_data():
    """Training data, and weight table"""
    train_all_imgs, train_all_masks, train_filenames = cache_tfrecord_to_nvme(TRAIN_FILE, NVME_DIR, "train")
    tr_imgs, tr_masks, val_imgs, val_masks = split_train_val(train_all_imgs, train_all_masks, train_filenames)
    val_hash = hashlib.md5(np.ascontiguousarray(val_masks).tobytes()).hexdigest()[:12]
    print(f"  Train: {len(tr_imgs)}  Val: {len(val_imgs)} (hash={val_hash}); test set untouched")

    weight_table = build_per_value_weight_table(get_or_compute_pixel_counts(tr_masks, TRAIN_FILE, COUNTS_CACHE_DIR, tag="train_only"))

    n_thick_val = 0
    for i in range(len(val_masks)):
        y = np.round(np.asarray(val_masks[i, ..., 0], dtype=np.float64) * MASK_SCALE, 4)
        n_thick_val += int(((y >= MONITOR_BINS[-2]) & (y < MONITOR_BINS[-1])).sum())
    if n_thick_val < MONITOR_MIN_PX:
        raise RuntimeError(f"Validation set has only {n_thick_val} thick-ice pixels; thick objective undefined")
    print(f"  Val thick-ice pixels ({MONITOR_BINS[-2]}-{MONITOR_BINS[-1]} cm): {n_thick_val:,}")

    data = dict(tr_imgs_tf=tf.constant(tr_imgs), tr_masks_tf=tf.constant(tr_masks),
                tr_masks=tr_masks, val_imgs=val_imgs, val_masks=val_masks)
    return data, weight_table


def train_and_evaluate_config(bg, tb, rf, seed, tag, data, weight_table, log_dir):
    backend.clear_session()
    gc.collect()
    tf.keras.utils.set_random_seed(seed) 

    loss_fn = make_quantile_loss(**LOSS_E_FLAGS, weight_table=weight_table, background_penalty=bg,
                                 thick_boost=tb, ratio_factor=rf)
    model = build_model(ARCH_NAME)
    lr_schedule = make_lr_schedule()
    model.compile(optimizer=Adam(learning_rate=lr_schedule, clipnorm=GRAD_CLIP), loss=loss_fn)
    train_ds = build_full_image_dataset(data["tr_imgs_tf"], data["tr_masks_tf"], data["tr_masks"], seed=seed)

    log_path = log_dir / f"{tag}_val_log.txt"
    log_path.unlink(missing_ok=True)
    cb = EMAValidation(data["val_imgs"], data["val_masks"], log_path=log_path, lr_schedule=lr_schedule)
    model.fit(train_ds, epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, callbacks=[cb, TerminateOnNaN()], verbose=2)
    pd.DataFrame(cb.history).to_csv(log_dir / f"{tag}_epoch_metrics.csv", index=False)

    result = None
    fm = cb.final_metrics
    if fm is not None and all(np.isfinite(fm[k]) for k in ("val_bMAE_q50", "val_MAE_thick", "val_halluc")):
        result = dict(final_epoch=len(cb.history), metrics=fm, per_bin=cb.final_per_bin)
    del model, train_ds, cb
    backend.clear_session()
    gc.collect()
    return result


def _thin_limit(best_thin):
    return float("inf") if HPO_THIN_MAE_TOL is None else (1.0 + HPO_THIN_MAE_TOL) * best_thin


def _rule_text(best_thin, thin_limit):
    return (f"Among Pareto trials with validation hallucination <= {HPO_HALLUC_MAX} (q50 >= {HALLUC_THRESH_CM} cm on "
            f"no-ice pixels, land and open water) and thin-ice MAE ({THIN_RANGE_CM[0]}-{THIN_RANGE_CM[1]} cm) <= "
            f"(1 + {HPO_THIN_MAE_TOL}) x best ({best_thin:.3f} cm -> limit {thin_limit:.3f} cm), rank by thick-ice "
            f"MAE; top {HPO_N_CANDIDATES} re-trained with seeds {[HPO_TRAIN_SEED] + HPO_CONFIRM_SEEDS}; recommend the "
            f"lowest MEAN thick-ice MAE among candidates whose MEAN metrics satisfy the same constraints. Tie-break: "
            f"if the gap to the runner-up is smaller than the larger of their seed standard deviations, choose the "
            f"lower mean hallucination; if that difference is also within seed noise, choose the smaller ratio_factor, "
            f"provided that no candidate has a lower hallucination on every shared seed; otherwise choose that candidate."
            f" The seed-by-seed check is done manually from confirm_trial_<n>_per_seed.csv. "
            f"No fallback: if no trial qualifies, nothing is selected automatically.")


def select_hpo_candidates(study, n_candidates=HPO_N_CANDIDATES):
    complete = [t for t in study.trials if t.state.name == "COMPLETE"]
    best_thin = float(np.nanmin([t.user_attrs.get("val_MAE_thin", np.nan) for t in complete]))
    thin_limit = _thin_limit(best_thin)

    def ok(t):
        return t.values[2] <= HPO_HALLUC_MAX and t.user_attrs.get("val_MAE_thin", np.inf) <= thin_limit

    eligible = [t for t in study.best_trials if ok(t)]
    rule_satisfied = len(eligible) > 0
    if not rule_satisfied:
        print("  No Pareto trial satisfies the selection rule; no candidates selected")
    candidates = sorted(eligible, key=lambda t: t.values[1])[:n_candidates]   # rank by thick-ice MAE
    return candidates, rule_satisfied, best_thin, thin_limit


def _seed_csv_path(log_dir, trial):
    return log_dir / f"confirm_trial_{trial:03d}_per_seed.csv"


def _load_seed_results(csv_path, bg, tb, rf):
    """Reuses finished seeds; rejects files from another configuration or protocol"""
    if not csv_path.exists():
        return {}
    df = pd.read_csv(csv_path)
    if "selection" not in df.columns or (df["selection"] != SELECTION_TAG).any():
        raise ValueError(f"{csv_path.name} was produced with a different protocol")
    if not np.allclose(df[["background_penalty", "thick_boost", "ratio_factor"]].to_numpy(),
                       np.array([[bg, tb, rf]] * len(df)), atol=1e-6):
        raise ValueError(f"{csv_path.name} belongs to a different configuration (stale file)")
    return {int(r["seed"]): {k: float(r[k]) if k in df.columns else float("nan") for k in CONFIRM_KEYS}
            for _, r in df.iterrows()}


def _save_seed_results(csv_path, results, bg, tb, rf):
    rows = [dict(seed=s, background_penalty=bg, thick_boost=tb, ratio_factor=rf, selection=SELECTION_TAG, **m)
            for s, m in sorted(results.items())]
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def confirm_trials(specs, data, weight_table, log_dir, thin_limit):
    """specs: list of dict(trial, bg, tb, rf, seed_metrics) where seed_metrics are the HPO_TRAIN_SEED results.
    Trains the missing confirmation seeds, aggregates mean +- std, and applies the rules"""
    rows = []
    for sp in specs:
        t, bg, tb, rf = sp["trial"], sp["bg"], sp["tb"], sp["rf"]
        csv_path = _seed_csv_path(log_dir, t)
        results = _load_seed_results(csv_path, bg, tb, rf)
        if HPO_TRAIN_SEED not in results:
            results[HPO_TRAIN_SEED] = {k: float(sp["seed_metrics"].get(k, float("nan"))) for k in CONFIRM_KEYS}
            _save_seed_results(csv_path, results, bg, tb, rf)
        for s in HPO_CONFIRM_SEEDS:
            if s in results:
                print(f"  Trial {t} seed {s}: reusing saved result")
                continue
            print(f"\n=== Confirm trial {t} (bg={bg:.4f} tb={tb:.4f} rf={rf:.4f}) seed={s} ===")
            res = train_and_evaluate_config(bg, tb, rf, seed=s, tag=f"confirm_t{t:03d}_s{s}",
                                            data=data, weight_table=weight_table, log_dir=log_dir)
            if res is None:
                print(f"  Trial {t} seed {s} diverged; not included in the mean")
                continue
            results[s] = {k: float(res["metrics"].get(k, float("nan"))) for k in CONFIRM_KEYS}
            _save_seed_results(csv_path, results, bg, tb, rf)

        df = pd.DataFrame([dict(seed=s, **m) for s, m in sorted(results.items())])
        row = dict(trial=t, background_penalty=bg, thick_boost=tb, ratio_factor=rf,
                   n_seeds=len(df), seeds=",".join(str(s) for s in sorted(results)))
        for k in CONFIRM_KEYS:
            row[f"{k}_mean"] = float(df[k].mean())
            row[f"{k}_std"] = float(df[k].std(ddof=1)) if len(df) > 1 else float("nan")
        rows.append(row)

    confirm_df = pd.DataFrame(rows).sort_values("val_MAE_thick_mean").reset_index(drop=True)
    confirm_df["satisfies_rule"] = [bool(r["val_halluc_mean"] <= HPO_HALLUC_MAX and
                                         r["val_MAE_thin_mean"] <= thin_limit) for _, r in confirm_df.iterrows()]
    passing = confirm_df[confirm_df["satisfies_rule"]].reset_index(drop=True)
    if len(passing) == 0:
        return confirm_df, None

    pick, reason = 0, "lowest mean thick-ice MAE"
    if len(passing) > 1:
        r0, r1 = passing.iloc[0], passing.iloc[1]
        gap = r1["val_MAE_thick_mean"] - r0["val_MAE_thick_mean"]
        noise = np.nanmax([r0["val_MAE_thick_std"], r1["val_MAE_thick_std"]])
        if np.isfinite(noise) and gap < noise:
            dh = r0["val_halluc_mean"] - r1["val_halluc_mean"]
            noise_h = np.nanmax([r0["val_halluc_std"], r1["val_halluc_std"]])
            if np.isfinite(noise_h) and abs(dh) >= noise_h:
                pick = 0 if dh <= 0 else 1
                reason = "thick-ice MAE within seed noise; lower mean hallucination"
            else:
                pick = 0 if r0["ratio_factor"] <= r1["ratio_factor"] else 1
                reason = ("thick-ice MAE and hallucination within seed noise; smaller ratio_factor "
                          "check seedwise hallucination manually")
        recommended = passing.iloc[pick].to_dict()
        recommended["gap_thick_top2_cm"] = float(gap)
        recommended["thick_noise_top2_cm"] = float(noise)
    else:
        recommended = passing.iloc[0].to_dict()
    recommended["selection_reason"] = reason
    return confirm_df, recommended


def _confirmation_lines(confirm_df, recommended):
    lines = ["## Multi-seed confirmation (mean +- std over seeds)", ""]
    if confirm_df is None or len(confirm_df) == 0:
        lines.append("No confirmation runs.")
    else:
        lines += ["| Trial | bg | tb | rf | seeds | MAE_thick | bMAE | halluc(%) | MAE_thin | MAE_overall | "
                  "bias_thick | cov80 | bPinball | rule |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in confirm_df.iterrows():
            lines.append(
                f"| {int(r['trial'])} | {r['background_penalty']:.3f} | {r['thick_boost']:.3f} "
                f"| {r['ratio_factor']:.3f} | {r['seeds']} "
                f"| {r['val_MAE_thick_mean']:.2f} +- {r['val_MAE_thick_std']:.2f} "
                f"| {r['val_bMAE_q50_mean']:.2f} +- {r['val_bMAE_q50_std']:.2f} "
                f"| {r['val_halluc_mean'] * 100:.2f} +- {r['val_halluc_std'] * 100:.2f} "
                f"| {r['val_MAE_thin_mean']:.2f} +- {r['val_MAE_thin_std']:.2f} "
                f"| {r['val_MAE_overall_mean']:.2f} +- {r['val_MAE_overall_std']:.2f} "
                f"| {r['val_bias_thick_mean']:+.2f} | {r['val_cov80_mean']:.2f} "
                f"| {r['val_bPinball_mean']:.3f} | {'yes' if r['satisfies_rule'] else 'no'} |")
    lines += ["", "## Recommended configuration", ""]
    if recommended is None:
        lines.append("None: no candidate satisfies the selection rule after confirmation (select manually)")
    else:
        lines.append(f"- Trial {int(recommended['trial'])}: background_penalty={recommended['background_penalty']:.4f}, "
                     f"thick_boost={recommended['thick_boost']:.4f}, ratio_factor={recommended['ratio_factor']:.4f}")
        lines.append(f"- Mean val thick-ice MAE={recommended['val_MAE_thick_mean']:.2f} cm, "
                     f"bMAE={recommended['val_bMAE_q50_mean']:.2f} cm, "
                     f"halluc={recommended['val_halluc_mean'] * 100:.2f} %, "
                     f"thin-ice MAE={recommended['val_MAE_thin_mean']:.2f} cm")
        lines.append(f"- Selection reason: {recommended['selection_reason']}")
        if "gap_thick_top2_cm" in recommended:
            lines.append(f"- Thick-ice MAE gap between the top two: {recommended['gap_thick_top2_cm']:.3f} cm "
                         f"(seed noise {recommended['thick_noise_top2_cm']:.3f} cm)")
    return lines


def _trial_row(t, star=""):
    p, v, ua = t.params, t.values, t.user_attrs
    return (f"| {t.number} | {star} | {p['background_penalty']:.3f} | {p['thick_boost']:.3f} "
            f"| {p['ratio_factor']:.3f} | {v[0]:.3f} | {v[1]:.2f} | {v[2] * 100:.2f} "
            f"| {ua.get('val_MAE_thin', float('nan')):.2f} | {ua.get('val_MAE_overall', float('nan')):.2f} "
            f"| {ua.get('val_bias_thick', float('nan')):+.2f} | {ua.get('val_cov80', float('nan')):.2f} "
            f"| {ua.get('val_bPinball', float('nan')):.3f} |")


TRIAL_HEADER = ("| Trial | Pareto | bg_penalty | thick_boost | ratio_factor | bMAE(cm) | MAE_thick(cm) | halluc(%) "
                "| MAE_thin(cm) | MAE_overall(cm) | bias_thick(cm) | cov80 | bPinball |\n"
                "|---|---|---|---|---|---|---|---|---|---|---|---|---|")


def save_hpo_report_md(study, candidates, rule_satisfied, best_thin, thin_limit, confirm_df, recommended):
    all_trials = study.trials
    pareto_numbers = {t.number for t in study.best_trials}
    lines = [
        f"# HPO Trial Report, loss E, {ARCH_NAME}", "",
        f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Sampler: multi-objective TPE (multivariate, {N_STARTUP} random start-up trials, seed=42)",
        f"Trials requested: {N_TRIALS} | Trials in study: {len(all_trials)}",
        f"Training seed: {HPO_TRAIN_SEED} for all trials; confirmation seeds {HPO_CONFIRM_SEEDS}",
        f"Protocol: {EPOCHS} epochs x {STEPS_PER_EPOCH} steps, cosine LR {LR_INIT} -> {LR_MIN}, no early stopping; "
        f"EMA of weights (momentum {EMA_MOMENTUM}) evaluated once at the end on the full validation set",
        f"Head bias init {HEAD_BIAS_INIT}; deterministic pipeline; weight table from the training split only",
        f"Objectives (all minimised, validation, final EMA weights): balanced MAE of q50 over bins {MONITOR_BINS} (cm), "
        f"thick-ice MAE of q50 ({MONITOR_BINS[-2]}-{MONITOR_BINS[-1]} cm), hallucination rate (q50 >= "
        f"{HALLUC_THRESH_CM} cm on no-ice pixels: land and open water)", "",
        "Search space:",
        "- background_penalty: [0.15, 2.0], log-uniform",
        "- thick_boost: [1.2, 4.0], uniform",
        "- ratio_factor: [1.0, 20.0], log-uniform", "",
        "## Pre-stated selection rule", "", _rule_text(best_thin, thin_limit), "",
        f"Rule satisfied at Pareto stage: {rule_satisfied}", "", "---", "",
        f"## Pareto-optimal trials ({len(pareto_numbers)} of {len(all_trials)}), sorted by thick-ice MAE", "",
        TRIAL_HEADER,
    ]
    for t in sorted(study.best_trials, key=lambda t: t.values[1]):
        lines.append(_trial_row(t, ""))
    lines += ["", "## Candidates selected for multi-seed confirmation", "",
              ", ".join(f"trial {t.number}" for t in candidates) if candidates else
              "None (rule not satisfied). Inspect the Pareto front", ""]
    lines += _confirmation_lines(confirm_df, recommended)
    lines += ["", "---", "", "## All trials", "", TRIAL_HEADER]
    for t in sorted(all_trials, key=lambda t: t.number):
        if t.state.name != "COMPLETE":
            p = t.params
            lines.append(f"| {t.number} | | {p.get('background_penalty', float('nan')):.3f} "
                         f"| {p.get('thick_boost', float('nan')):.3f} | {p.get('ratio_factor', float('nan')):.3f} "
                         f"| — | — | — | — | — | — | — | {t.state.name} |")
        else:
            lines.append(_trial_row(t, "^" if t.number in pareto_numbers else ""))
    path = HPO_LOG_DIR / f"hpo_report_{ARCH_NAME}.md"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"HPO report saved: {path}")


def _save_study(study, path):
    try:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(study, f)
        tmp.replace(path)
    except Exception as e:
        print(f"  WARNING: could not save study ({e}); continuing")


def run_hpo_mode():
    print(f"[{dt.now()}] HPO loss E, arch: {ARCH_NAME} | n_trials={N_TRIALS} | protocol={SELECTION_TAG}")
    data, weight_table = load_hpo_data()
    trial_log_path = HPO_LOG_DIR / f"trial_log_{ARCH_NAME}.jsonl"
    study_path = HPO_LOG_DIR / f"study_{ARCH_NAME}.pkl"

    def objective(trial):
        bg = trial.suggest_float("background_penalty", 0.15, 2.0, log=True)
        tb = trial.suggest_float("thick_boost", 1.2, 4.0)
        rf = trial.suggest_float("ratio_factor", 1.0, 20.0, log=True)
        print(f"\n=== Trial {trial.number}: bg={bg:.4f}  tb={tb:.3f}  rf={rf:.3f}  seed={HPO_TRAIN_SEED} ===")

        res = train_and_evaluate_config(bg, tb, rf, seed=HPO_TRAIN_SEED, tag=f"trial_{trial.number:03d}",
                                        data=data, weight_table=weight_table, log_dir=HPO_LOG_DIR)
        if res is None:    #diverged: Optuna records the trial as FAIL
            return float("nan"), float("nan"), float("nan")

        m = res["metrics"]
        for k, v in m.items():
            trial.set_user_attr(k, float(v))
        trial.set_user_attr("final_epoch", int(res["final_epoch"]))
        trial.set_user_attr("per_bin", res["per_bin"])
        print(f"  Trial {trial.number} (EMA final): MAE_thick={m['val_MAE_thick']:.2f}cm  "
              f"bMAE={m['val_bMAE_q50']:.3f}cm  halluc={m['val_halluc'] * 100:.2f}%  "
              f"MAE_thin={m['val_MAE_thin']:.2f}cm  bias_thick={m['val_bias_thick']:+.2f}  cov80={m['val_cov80']:.2f}")
        with open(trial_log_path, "a") as f:
            f.write(json.dumps(dict(trial=trial.number, background_penalty=bg, thick_boost=tb, ratio_factor=rf,
                                    seed=HPO_TRAIN_SEED, final_epoch=res["final_epoch"], selection=SELECTION_TAG,
                                    **m, per_bin=res["per_bin"])) + "\n")
        return m["val_bMAE_q50"], m["val_MAE_thick"], m["val_halluc"]

    if study_path.exists():
        with open(study_path, "rb") as f:
            study = pickle.load(f)
        print(f"  Resumed study from {study_path.name} ({len(study.trials)} trials) "
              f"Delete this file to start a fresh study")
    else:
        sampler = optuna.samplers.TPESampler(seed=42, multivariate=True, n_startup_trials=N_STARTUP)
        study = optuna.create_study(study_name=f"lossE_hpo_{ARCH_NAME}",
                                    directions=["minimize", "minimize", "minimize"], sampler=sampler)
    try:
        study.set_metric_names(["val_bMAE_q50", "val_MAE_thick", "val_halluc"])
    except Exception:
        pass

    n_done = sum(t.state.is_finished() for t in study.trials)
    n_remaining = max(0, N_TRIALS - n_done)
    print(f"  Trials already finished: {n_done} -> running {n_remaining} more")
    if n_remaining > 0:
        study.optimize(objective, n_trials=n_remaining, callbacks=[lambda s, t: _save_study(s, study_path)])

    complete = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not complete:
        print("No trial completed successfully; see the per-trial validation logs. Stopping.")
        return

    # Pareto front
    pareto = study.best_trials
    print(f"\n{'=' * 70}\nPARETO FRONT: {len(pareto)} non-dominated trials\n{'=' * 70}")
    rows = []
    for t in pareto:
        ua = {k: v for k, v in t.user_attrs.items() if k != "per_bin"}
        rows.append(dict(trial=t.number, **t.params, bMAE=t.values[0], MAE_thick=t.values[1],
                         halluc_rate_pct=t.values[2] * 100, **{k: v for k, v in ua.items()
                                                                if k not in ("val_bMAE_q50", "val_MAE_thick")}))
        print(f"  Trial {t.number}: bg={t.params['background_penalty']:.3f} tb={t.params['thick_boost']:.3f} "
              f"rf={t.params['ratio_factor']:.3f} | MAE_thick={t.values[1]:.2f} bMAE={t.values[0]:.3f} "
              f"halluc={t.values[2] * 100:.2f}% MAE_thin={ua.get('val_MAE_thin', float('nan')):.2f}")
    pareto_path = HPO_LOG_DIR / f"pareto_front_{ARCH_NAME}.csv"
    pd.DataFrame(rows).sort_values("MAE_thick").to_csv(pareto_path, index=False)
    print(f"\nPareto front saved: {pareto_path}\nTrial log: {trial_log_path}")

    #Pre-stated rule
    candidates, rule_satisfied, best_thin, thin_limit = select_hpo_candidates(study)
    if not candidates:
        save_hpo_report_md(study, [], rule_satisfied, best_thin, thin_limit, None, None)
        print("\nNo candidates satisfy the rule. Inspect Pareto front, set MANUAL_CANDIDATES and "
              "MANUAL_SELECTION_RULE, and run --mode confirm")
        return

    print(f"\nCandidates for confirmation: {[t.number for t in candidates]}")
    specs = [dict(trial=t.number, bg=t.params["background_penalty"], tb=t.params["thick_boost"],
                  rf=t.params["ratio_factor"], seed_metrics=t.user_attrs) for t in candidates]
    confirm_df, recommended = confirm_trials(specs, data, weight_table, HPO_LOG_DIR, thin_limit)
    confirm_df.to_csv(HPO_LOG_DIR / f"confirmation_{ARCH_NAME}.csv", index=False)
    if recommended is not None:
        with open(HPO_LOG_DIR / f"recommended_config_{ARCH_NAME}.json", "w") as f:
            json.dump(recommended, f, indent=2, default=float)
        print(f"\nRecommended: trial {int(recommended['trial'])}  bg={recommended['background_penalty']:.4f}  "
              f"tb={recommended['thick_boost']:.4f}  rf={recommended['ratio_factor']:.4f}  "
              f"(mean thick-ice MAE={recommended['val_MAE_thick_mean']:.2f} cm; {recommended['selection_reason']})")
    else:
        print("\nNo candidate satisfies the rule after confirmation; select manually and run --mode confirm")
    save_hpo_report_md(study, candidates, rule_satisfied, best_thin, thin_limit, confirm_df, recommended)


# Mode: confirm (manual candidates)
def load_trial_records(jsonl_path):
    recs, counts = {}, {}
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            recs[r["trial"]] = r
            counts[r["trial"]] = counts.get(r["trial"], 0) + 1
    dups = sorted(t for t, c in counts.items() if c > 1)
    if dups:
        print(f"  WARNING: trial numbers {dups} occur more than once in {jsonl_path.name}; using the last occurrence")
    return recs


def run_confirm_mode():
    if not MANUAL_CANDIDATES:
        raise ValueError("Set MANUAL_CANDIDATES before running --mode confirm")
    if not MANUAL_SELECTION_RULE.strip():
        raise ValueError("Set MANUAL_SELECTION_RULE before running")
    print(f"[{dt.now()}] Manual confirmation, arch: {ARCH_NAME} | trials={MANUAL_CANDIDATES}")

    jsonl_path = HPO_LOG_DIR / f"trial_log_{ARCH_NAME}.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"HPO trial log not found: {jsonl_path}")
    recs = load_trial_records(jsonl_path)

    specs = []
    for t in MANUAL_CANDIDATES:
        if t not in recs:
            raise KeyError(f"Trial {t} not found in {jsonl_path.name}")
        r = recs[t]
        if r.get("selection") != SELECTION_TAG:
            raise ValueError(f"Trial {t} in the log was produced with a different protocol")
        p = (float(r["background_penalty"]), float(r["thick_boost"]), float(r["ratio_factor"]))
        expected = MANUAL_PARAM_CHECK.get(t)
        if expected is not None and not np.allclose(p, expected, atol=6e-4):
            raise ValueError(f"Trial {t}: log parameters {p} do not match {expected}")
        specs.append(dict(trial=t, bg=p[0], tb=p[1], rf=p[2], seed_metrics=r))
        print(f"  Trial {t}: bg={p[0]:.4f}  tb={p[1]:.4f}  rf={p[2]:.4f}")

    best_thin = float(np.nanmin([r.get("val_MAE_thin", np.nan) for r in recs.values()]))
    thin_limit = _thin_limit(best_thin)

    data, weight_table = load_hpo_data()
    confirm_df, recommended = confirm_trials(specs, data, weight_table, HPO_LOG_DIR, thin_limit)
    confirm_df.to_csv(HPO_LOG_DIR / f"confirmation_manual_{ARCH_NAME}.csv", index=False)
    if recommended is not None:
        with open(HPO_LOG_DIR / f"recommended_config_manual_{ARCH_NAME}.json", "w") as f:
            json.dump(recommended, f, indent=2, default=float)

    lines = [f"# Manual confirmation, loss E, {ARCH_NAME}", "",
             f"Date: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}", "",
             "## Why manual selection", "",
             "The pre-stated rule selected no candidate:", "", _rule_text(best_thin, thin_limit), "",
             "## Manual selection rule (stated before the confirmation runs)", "", MANUAL_SELECTION_RULE, "",
             f"Candidates: {MANUAL_CANDIDATES}", "",
             f"After confirmation, the same constraints (hallucination <= {HPO_HALLUC_MAX}, thin-ice MAE <= "
             f"{thin_limit:.3f} cm) are applied to the seed means; candidates are ranked by mean thick-ice MAE with "
             f"the same tie-break.", ""]
    lines += _confirmation_lines(confirm_df, recommended)
    path = HPO_LOG_DIR / f"confirmation_manual_{ARCH_NAME}.md"
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nReport saved: {path}")


if __name__ == "__main__":
    print(f"Starting: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}")
    if args.mode == "hpo":
        run_hpo_mode()
    else:
        run_confirm_mode()
    print(f"Finished: {dt.now().strftime('%Y-%m-%d %H:%M:%S')}")
