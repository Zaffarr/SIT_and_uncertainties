# Probabilistic sea ice thickness estimation in the Baltic Sea

Companion code (´SIT_and_uncertainties') for the manuscript in preparation:

> Zaffar, Z., Karvonen, J., Sohrab, F., Visa, A., Mäkynen, M., and Gabbouj, M. (in preparation).
> To be titled: *Multimodal Deep Learning for Baltic Sea Ice Thickness and Uncertainty Estimation: A Comparative Study*.

Once the paper is submitted, posted as a preprint, or published, this section will be updated with the full citation and DOI. 
In the meantime, if you use this code, please cite this repository:

> Zaffar, Z., et al. (2026). *Probabilistic sea-ice thickness estimation in the Baltic Sea* [Computer software].
> GitHub. https://github.com/Zaffarr/SIT_and_uncertainties

The model estimates level-ice thickness (2–61 cm) from Sentinel-1 SAR, AMSR2 brightness temperatures, and HIGHTSI model output 
with deep quantile regression (`q10`, `q25`, `q50`, `q75`, `q90`). The 80% prediction intervals are recalibrated with 
conformalized quantile regression (CQR).

## Layout

```
SIT_and_uncertainties/       shared code
  config.py                  constants (input scaling, thickness bins, quantiles, training protocol, final loss weights)
  data.py                    TFRecord reading and caching, train/validation split, oversampling, augmentation
  losses.py                  loss family A0-F, GPL loss (G), inverse-frequency weight table
  models.py                  monotone quantile head and the eight architectures
  training.py                learning-rate schedule, EMA/validation callback, one training run
  metrics.py                 test metrics (MAE, bias, pinball, coverage, CE, hallucination rate)
  calibration.py             Mondrian CQR and comparison with the ice-chart bounds
  analysis.py                seasonal, HIGHTSI-baseline, channel-ablation and distance-to-edge analyses
  plots.py                   figures
  phasea_loss_ablation.py    Phase A: loss ablation (Sect. [3.3], Table [3])
  phaseb_hpo.py              Phase B: loss hyperparameter optimisation (Sect. [3.4], Table [4])
  phasec_architectures.py    Phase C: architecture comparison, selection, CQR and evaluation (Sects. [3.5]-[3.6], Table [5])
  slurm.sh                   an example of slurm settings to run code
```

## Data

The scripts read GZIP-compressed TFRecords with the features `image` (256 x 256 x 10, float32), `mask`
(256 x 256 x 1, thickness / 61 cm; 0 = land, 1 cm = open water) and `filename`
(`paired_mask_<id>_<yyyymmddHHMMSS>_patch_<n>`). For the test set, a second file with the features `tcl_norm`,
`tcu_norm` (ice-chart minimum and maximum thickness, divided by 51 and 81 cm) and `filename` is needed for the 
comparison with the ice-chart bounds.

 Channel; Content; Scaling
 0-2; Sentinel-1 HH, HV, HH/HV cross-correlation; / 255 
 3-8; AMSR2 V-pol, 6.9, 10.7, 18.7, 23.8, 36.5, 89 GHz; / 34960 
 9; HIGHTSI ice thickness; / 57 cm

Input data sources: Sentinel-1 SAR, AMSR2, and HIGHTSI (thermodynamic data)
Reference data source: FMI ice charts
The link or instructions on how to access the data will be given here when the dataset is made public.

Splits: the validation subset is the training-file scenes with IDs 1-1164. For CQR, the test set is split
chronologically at patch 1307 (calibration: November 2019 to early March 2020; evaluation: March to May 2020).

## Reproducing the paper

All scripts take `--results_root` (output folder) and `--cache_dir` (fast local disk; the TFRecords are cached
there as memory-mapped arrays on the first run). Seeds are 17 r + 42 for run r, so runs are paired across
configurations and architectures.

**Phase A, loss ablation** Configurations A0, A, B, C, D, E, F and the GPL settings G0 and G1, three seeds each
(42, 59, 76), U-Net, fixed loss weights η = [0.5], κ = [3.0], γ = [5.0].

```
python phasea_loss_ablation.py --mode train --loss E \
    --train_tfrecord data/train.tfrecord --test_tfrecord data/test.tfrecord \
    --cache_dir $TMPDIR --results_root results/ablation
python phasea_loss_ablation.py --mode train --loss G --tag G0 --beta [0.5] --w_cap [20] ...
python phasea_loss_ablation.py --mode train --loss G --tag G1 --beta [0.75] --w_cap [30] ...
python phasea_loss_ablation.py --mode aggregate --results_root results/ablation
```

`ablation_summary_key_metrics.csv` gives Table [3].

**Phase B, hyperparameter optimisation of loss E** 45 trials of multi-objective TPE (10 random start-up trials)
on the validation subset with seed 42, then the pre-stated selection rule and confirmation of the three
candidates with seeds 59 and 76.

```
python phaseb_hpo.py --mode hpo --train_tfrecord data/train.tfrecord \
    --cache_dir $TMPDIR --results_root results/hpo
```

The report is `hpo_trials/hpo_report_cnn_unet_single.md`. The last tie-break of the rule (no candidate may have
a lower hallucination rate on every shared seed) is checked manually from `confirm_trial_<n>_per_seed.csv`. The
script therefore marks its own recommendation (trial 40, the smaller γ) as provisional; the seed-by-seed check
selects **trial 14**, which is used in the paper.

**Phase C, architectures and evaluation** Eight single-encoder/single-decoder architectures, five seeds each
(42, 59, 76, 93, 110), loss E with the trial-14 weights.

```
for a in unet, unet_attn_bottleneck, unet_attn_c3, attention_unet, convnext_unet, hrnet, cross_attn_hybrid, physics_gated; do
  python phasec_architectures.py --mode train --arch_name $a \
      --train_tfrecord data/train.tfrecord --test_tfrecord data/test.tfrecord \
      --test_bounds_tfrecord data/test_bounds.tfrecord \
      --cache_dir $TMPDIR --results_root results/architectures
done
python phasec_architectures.py --mode aggregate --results_root results/architectures
```

`selection_report.md` applies the validation-based selection rule (thick-ice MAE, then hallucination rate, then
overall MAE, then inference time and parameter count; differences within seed noise count as ties) and selects
the U-Net. Each architecture folder also contains the ensemble test metrics, the CQR results (`cqr_*`), the
seasonal and monthly tables, the HIGHTSI baseline and the figures.

## Settings used in the paper

Loss E weights (trial 14), η (background) = 1.9126245055370488, κ (thick-ice boost) = 1.4917180302485789, γ (underestimation) = 3.230034118918245
Command-line names, `--bg` = η, `--tb` = κ, `--rf` = γ 
Training, 40 epochs x 350 steps, batch 32, Adam, gradient-norm clipping 0.5, cosine decay 3e-5 to 1e-7, no early stopping
Weights used, exponential moving average of the weights (momentum 0.99943, about 5 epochs) at the end of training
Oversampling, images weighted by 1 + 4 x (fraction of ice pixels thicker than 30 cm)
Hallucination rate, share of no-ice pixels (land and open water, y <= 1 cm) with q50 >= 2 cm
CQR, Mondrian, grouped by predicted q50 bin (2-5, 5-15, 15-30, 30-61.1 cm), alpha = 0.2

Runtime: one architecture with five seeds takes about [3] h on one [GPU]

## License

MIT, see `LICENSE`.
