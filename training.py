"""Learning-rate schedule and the validation/EMA callback used in all three phases"""
import numpy as np
import tensorflow as tf
from pathlib import Path
from scipy.stats import spearmanr

from SIT_and_uncertainties.config import (EPOCHS, STEPS_PER_EPOCH, LR_INIT, LR_MIN, EMA_MOMENTUM, QUANTILES, MASK_SCALE,
                              ICE_MIN_NORM, EPSILON, MONITOR_BINS, MONITOR_MIN_PX, THIN_RANGE_CM, HALLUC_THRESH_CM,
                              Q10, Q50, Q90)


def setup_gpu():
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.optimizer.set_jit(True)


def make_lr_schedule():
    return tf.keras.optimizers.schedules.CosineDecay(
        initial_learning_rate=LR_INIT, decay_steps=EPOCHS * STEPS_PER_EPOCH, alpha=LR_MIN / LR_INIT)


class EMAValidation(tf.keras.callbacks.Callback):
    """Evaluates the FULL validation set every epoch, accumulating sums over all pixels (independent of batching),
    and keeps an EMA of the trainable weights (updated after every training step). At the end of training the EMA
    weights are swapped in, evaluated once (self.final_metrics) and saved to final_path.
    Optional:
      monitor + best_path: raw weights at epoch with lowest `monitor` are saved to best_path
      last_raw_path: raw weights of the last epoch
      loss_params: dict(weight_table, background_penalty, thick_boost, ratio_factor); adds the loss-E value
                            on the full validation set ("val_loss_full") to the metrics"""
    def __init__(self, val_imgs, val_masks, log_path=None, ema_momentum=EMA_MOMENTUM, lr_schedule=None,
                 monitor=None, best_path=None, final_path=None, last_raw_path=None, loss_params=None,
                 batch_size=16, bins=MONITOR_BINS, min_px=MONITOR_MIN_PX, thin_range=THIN_RANGE_CM,
                 halluc_thresh_cm=HALLUC_THRESH_CM, spearman_total=200_000, seed=0, verbose=True, tag="EMAVal"):
        super().__init__()
        self.val_imgs, self.val_masks = val_imgs, val_masks
        self.log_path = Path(log_path) if log_path is not None else None
        self.ema_momentum = float(ema_momentum)
        self.lr_schedule = lr_schedule
        self.monitor = monitor
        self.best_path = Path(best_path) if best_path is not None else None
        self.final_path = Path(final_path) if final_path is not None else None
        self.last_raw_path = Path(last_raw_path) if last_raw_path is not None else None
        self.loss_params = None
        if loss_params is not None:
            wt = loss_params["weight_table"]
            wt = wt.numpy() if hasattr(wt, "numpy") else np.asarray(wt)
            self.loss_params = dict(weight_table=wt.astype(np.float64), bg=float(loss_params["background_penalty"]),
                                    tb=float(loss_params["thick_boost"]), rf=float(loss_params["ratio_factor"]))
        self.batch_size = batch_size
        self.bins = np.asarray(bins, dtype=np.float64)
        self.bin_names = [f"{lo:.0f}-{hi:.0f}cm" for lo, hi in zip(self.bins[:-1], self.bins[1:])]
        self.min_px = min_px
        self.thin_lo, self.thin_hi = thin_range
        self.halluc_thresh = halluc_thresh_cm
        n_batches = int(np.ceil(len(val_imgs) / batch_size))
        self.sp_per_batch = max(1, spearman_total // max(n_batches, 1))
        self.seed, self.verbose, self.tag = seed, verbose, tag
        self.taus = np.asarray(QUANTILES, dtype=np.float64)
        self.history = []
        self.best_score, self.best_epoch = np.inf, -1
        self.final_metrics, self.final_per_bin, self.final_epoch = None, None, None
        self._ema_vars, self._ema_update_fn = None, None

    def _evaluate(self):
        nb, nq = len(self.bins) - 1, len(self.taus)
        pin_bin = np.zeros((nb, nq))
        n_bin = np.zeros(nb)
        err_bin = np.zeros(nb)
        abs_bin = np.zeros(nb)
        cov_bin = np.zeros(nb)
        iw_bin = np.zeros(nb)
        S_pin = n_all = abs_all = err_all = cov_all = iw_all = 0.0
        n_thin = abs_thin = 0.0
        S_bg = 0.0
        n_bg = 0
        n_noice = n_halluc = 0
        L_pin = L_w = L_under = L_wr = L_bg = 0.0
        L_nbg = 0
        sp_iw, sp_ae = [], []
        rng = np.random.default_rng(self.seed)

        for s in range(0, len(self.val_imgs), self.batch_size):
            x = np.asarray(self.val_imgs[s:s + self.batch_size], dtype=np.float32)
            y_norm = np.asarray(self.val_masks[s:s + self.batch_size, ..., 0], dtype=np.float32)
            q_norm = self.model(x, training=False).numpy().astype(np.float32)

            #loss E on the validation set
            if self.loss_params is not None:
                lp = self.loss_params
                ice_l = y_norm > np.float32(ICE_MIN_NORM)
                bg_l = ~ice_l
                y_cm = (y_norm * np.float32(MASK_SCALE)).astype(np.float64)
                q_cm = (q_norm * np.float32(MASK_SCALE)).astype(np.float64)
                idx = np.clip(np.round(y_cm), 0, 61).astype(np.int64)
                omega = lp["weight_table"][idx] * ice_l
                ramp = np.clip((y_cm - 15.0) / 15.0, 0.0, 1.0) + 0.75 * np.clip((y_cm - 30.0) / 31.0, 0.0, 1.0)
                pscale = 1.0 + (lp["tb"] - 1.0) * ramp
                r_all = y_cm[..., None] - q_cm
                pin_sum = np.maximum(self.taus * r_all, (self.taus - 1.0) * r_all).sum(axis=-1)
                under = np.maximum(0.0, y_cm - q_cm[..., Q50])
                L_pin += float((omega * pscale * pin_sum).sum())
                L_w += float(omega.sum())
                L_under += float((omega * ramp * under).sum())
                L_wr += float((omega * ramp).sum())
                L_bg += float((np.abs(q_cm) * bg_l[..., None]).sum())
                L_nbg += int(bg_l.sum())

            #diagnostics
            y = np.round(y_norm.astype(np.float64) * MASK_SCALE, 4)
            q = q_norm.astype(np.float64) * MASK_SCALE
            ice = y > ICE_MIN_NORM * MASK_SCALE
            no_ice = ~ice
            n_noice += int(no_ice.sum())
            n_halluc += int((no_ice & (q[..., Q50] >= self.halluc_thresh)).sum())
            S_bg += float(np.abs(q[~ice]).sum())
            n_bg += int((~ice).sum())
            yi, qi = y[ice], q[ice]
            if yi.size == 0:
                continue
            r = yi[:, None] - qi
            pin = np.maximum(self.taus * r, (self.taus - 1.0) * r)
            e50 = qi[:, Q50] - yi
            inside = (yi >= qi[:, Q10]) & (yi <= qi[:, Q90])
            iw = qi[:, Q90] - qi[:, Q10]
            S_pin += float(pin.sum())
            n_all += yi.size
            abs_all += np.abs(e50).sum()
            err_all += e50.sum()
            cov_all += inside.sum()
            iw_all += iw.sum()
            tm = (yi >= self.thin_lo) & (yi < self.thin_hi)
            n_thin += tm.sum()
            abs_thin += np.abs(e50[tm]).sum()
            b = np.digitize(yi, self.bins) - 1
            for k in range(nb):
                m = b == k
                if not m.any():
                    continue
                pin_bin[k] += pin[m].sum(axis=0)
                n_bin[k] += m.sum()
                err_bin[k] += e50[m].sum()
                abs_bin[k] += np.abs(e50[m]).sum()
                cov_bin[k] += inside[m].sum()
                iw_bin[k] += iw[m].sum()
            pick = rng.choice(yi.size, size=min(self.sp_per_batch, yi.size), replace=False)
            sp_iw.append(iw[pick].astype(np.float32))
            sp_ae.append(np.abs(e50[pick]).astype(np.float32))

        nan = float("nan")
        valid = n_bin >= self.min_px
        k_thick = nb - 1
        metrics = {}
        if self.loss_params is not None:
            lp = self.loss_params
            loss_pin, loss_under = L_pin / max(L_w, EPSILON), L_under / max(L_wr, EPSILON)
            loss_bg = L_bg / (max(L_nbg, 1) * nq)
            metrics.update({"val_loss_full": float(loss_pin + lp["rf"] * loss_under + lp["bg"] * loss_bg),
                            "val_loss_pin": float(loss_pin), "val_loss_under": float(loss_under),
                            "val_loss_bg": float(loss_bg)})
        metrics.update({
            #balanced pinball: per-bin mean over pixels and quantiles, then equal-weight mean over valid bins
            "val_bPinball": float((pin_bin[valid] / n_bin[valid, None]).mean()) if valid.any() else nan,
            "val_bMAE_q50": float((abs_bin[valid] / n_bin[valid]).mean()) if valid.any() else nan,
            "val_pin_ice": float(S_pin / (n_all * nq)) if n_all else nan,
            "val_pin_thick": float(pin_bin[k_thick].sum() / (n_bin[k_thick] * nq)) if valid[k_thick] else nan,
            "val_MAE_thick": float(abs_bin[k_thick] / n_bin[k_thick]) if valid[k_thick] else nan,
            "val_bias_thick": float(err_bin[k_thick] / n_bin[k_thick]) if valid[k_thick] else nan,
            "val_cov80_thick": float(cov_bin[k_thick] / n_bin[k_thick]) if valid[k_thick] else nan,
            "val_halluc": float(n_halluc / max(n_noice, 1)),
            "val_MAE_thin": float(abs_thin / n_thin) if n_thin else nan,
            "val_MAE_overall": float(abs_all / n_all) if n_all else nan,
            "val_bias_overall": float(err_all / n_all) if n_all else nan,
            "val_cov80": float(cov_all / n_all) if n_all else nan,
            "val_IW_cm": float(iw_all / n_all) if n_all else nan,
            "val_bg_abs_cm": float(S_bg / (max(n_bg, 1) * nq)),
            "val_n_bins_used": int(valid.sum()),
        })
        for i, tau in enumerate(QUANTILES):
            metrics[f"val_bPin_q{int(round(tau * 100)):02d}"] = (float((pin_bin[valid, i] / n_bin[valid]).mean())
                                                                 if valid.any() else nan)
        if sp_iw:
            iw_s, ae_s = np.concatenate(sp_iw), np.concatenate(sp_ae)
            metrics["val_spearman"] = float(spearmanr(iw_s, ae_s)[0]) if iw_s.size > 100 else nan

        per_bin = {}
        for k, name in enumerate(self.bin_names):
            if valid[k]:
                nk = n_bin[k]
                per_bin[name] = dict(pinball=float(pin_bin[k].sum() / (nk * nq)), mae=float(abs_bin[k] / nk),
                                     bias=float(err_bin[k] / nk), cov80=float(cov_bin[k] / nk),
                                     iw=float(iw_bin[k] / nk), n=int(nk))
        return metrics, per_bin

    def _line(self, prefix, metrics, per_bin):
        return (f"{prefix}  " + "  ".join(f"{k}={v:.4g}" for k, v in metrics.items()) + " | " +
                "  ".join(f"[{n}] pin={d['pinball']:.2f} mae={d['mae']:.2f} bias={d['bias']:+.2f} "
                          f"cov80={d['cov80']:.2f} iw={d['iw']:.2f} n={d['n']}" for n, d in per_bin.items()))

    def _write(self, line):
        if self.verbose:
            print(f"  [{self.tag}] {line}")
        if self.log_path is not None:
            with open(self.log_path, "a") as f:
                f.write(line + "\n")

    def _current_lr(self):
        try:
            if self.lr_schedule is not None:
                return float(self.lr_schedule(self.model.optimizer.iterations))
            return float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))
        except Exception:
            return float("nan")

    #EMA of trainable weights
    def on_train_begin(self, logs=None):
        tv = self.model.trainable_variables
        self._ema_vars = [tf.Variable(np.array(v.numpy()), trainable=False, name=f"ema_{i}") for i, v in enumerate(tv)]
        m = tf.constant(self.ema_momentum, dtype=tf.float32)

        @tf.function
        def _update():
            for e, v in zip(self._ema_vars, self.model.trainable_variables):
                e.assign(m * e + (1.0 - m) * tf.cast(tf.convert_to_tensor(v), e.dtype))
        self._ema_update_fn = _update

    def on_train_batch_end(self, batch, logs=None):
        self._ema_update_fn()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        metrics, per_bin = self._evaluate()
        metrics["lr"] = self._current_lr()
        metrics["train_loss"] = float(logs.get("loss", np.nan))
        self.history.append(dict(epoch=epoch + 1, **metrics))
        self._write(self._line(f"ep{epoch + 1:2d}", metrics, per_bin))

        if self.monitor is not None and self.best_path is not None:
            score = metrics.get(self.monitor, float("nan"))
            if np.isfinite(score) and score < self.best_score:
                self.best_score, self.best_epoch = score, epoch + 1
                self.model.save_weights(str(self.best_path))
                if self.verbose:
                    print(f"    -> best {self.monitor}={score:.4f}  ep={epoch + 1}")

    def on_train_end(self, logs=None):
        if self.last_raw_path is not None:
            self.model.save_weights(str(self.last_raw_path))
        if self.monitor is not None and self.best_path is not None and self.best_epoch < 0:
            print(f"  WARNING: {self.monitor} was never finite; saving last raw weights as {self.best_path.name}")
            self.model.save_weights(str(self.best_path))
            self.best_epoch = len(self.history)
            self.best_score = float(self.history[-1].get(self.monitor, float("nan"))) if self.history else float("nan")
        #swap in the EMA weights, validate once, save as final
        for v, e in zip(self.model.trainable_variables, self._ema_vars):
            v.assign(e.numpy())
        metrics, per_bin = self._evaluate()
        self.final_metrics, self.final_per_bin, self.final_epoch = dict(metrics), per_bin, len(self.history)
        if self.final_path is not None:
            self.model.save_weights(str(self.final_path))
        self._write(self._line(f"EMA_final(ep{len(self.history)})", metrics, per_bin))
