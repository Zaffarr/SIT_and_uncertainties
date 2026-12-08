"""Constants shared by all three phases"""
import re

#images and scaling
IMG_FULL = (256, 256)
N_CHANNELS = 10
MASK_SCALE = 61.0
MASK_UPPER_LIMIT = 81.0
TCL_SCALE = 51.0  # tcl normalised by 51cm max
TCU_SCALE = 81.0  # tcu normalised by 81cm max; same as MASK_UPPER_LIMIT used to clip predictions
S1_SCALE = 255.0
AMSR2_SCALE = 34960.0
HIGHTSI_SCALE = 57.0
EPSILON = 1e-7
ICE_MIN_NORM = 1.0 / MASK_SCALE

#training protocol (identical in all phases)
BATCH_SIZE = 32
EPOCHS = 40
STEPS_PER_EPOCH = 350
LR_INIT = 3e-5
LR_MIN = 1e-7
GRAD_CLIP = 0.5
EMA_MOMENTUM = 0.99943   #1/(1-m) ~ 1754 steps ≈ 5 epochs at 350 steps/epoch
HEAD_BIAS_INIT = -2.46   #softplus(-2.46)*61 ~ 5 cm per quantile step at initialisation
OVERSAMPLE_ALPHA = 4.0
SMOOTHING = 0.1
DETERMINISTIC_PIPELINE = True

# splits
VAL_ID_MIN, VAL_ID_MAX = 1, 1164
FNAME_ID_RE = re.compile(r"paired_mask_(\d+)_")
FNAME_TS_RE = re.compile(r"paired_mask_\d+_(\d{14})_")
CQR_SPLIT_INDEX = 1307

# quantiles and evaluation
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]
N_QUANTILES = len(QUANTILES)
Q_IDX = {q: i for i, q in enumerate(QUANTILES)}
Q10, Q25, Q50, Q75, Q90 = 0, 1, 2, 3, 4
EVAL_BINS = [2, 5, 15, 30, 61.1]
MONITOR_BINS = EVAL_BINS
MONITOR_MIN_PX = 50
THIN_RANGE_CM = (2.0, 15.0)
HALLUC_THRESH_CM = 2.0  #hallucination: q50 >= 2 cm on no-ice pixels (y <= 1 cm: open water AND land)
CQR_ALPHA = 0.20  #target miscoverage -> 80% coverage

#loss E hyperparameters: HPO trial 14 (full precision from the confirmation file)
LOSS_E_PARAMS = dict(background_penalty=1.9126245055370488, thick_boost=1.4917180302485789,
                     ratio_factor=3.230034118918245)


def run_seed(run):
    return run * 17 + 42
