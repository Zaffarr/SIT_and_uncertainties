"""Reading, caching and splitting the TFRecords; training dataset with thick-ice oversampling"""
import re
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from datetime import datetime as dt

from SIT_and_uncertainties.config import (IMG_FULL, N_CHANNELS, BATCH_SIZE, MASK_SCALE, TCL_SCALE, TCU_SCALE, ICE_MIN_NORM,
                              OVERSAMPLE_ALPHA, DETERMINISTIC_PIPELINE, VAL_ID_MIN, VAL_ID_MAX, FNAME_ID_RE,
                              FNAME_TS_RE, CQR_SPLIT_INDEX)

AUTOTUNE = tf.data.AUTOTUNE


def parse_full_image(example_proto):
    feat = tf.io.parse_single_example(example_proto, {
        "image": tf.io.FixedLenFeature([], tf.string),
        "mask": tf.io.FixedLenFeature([], tf.string),
        "filename": tf.io.FixedLenFeature([], tf.string),
    })
    image = tf.reshape(tf.io.parse_tensor(feat["image"], tf.float32), [*IMG_FULL, N_CHANNELS])
    mask = tf.reshape(tf.io.parse_tensor(feat["mask"],  tf.float32), [*IMG_FULL, 1])
    filename = feat["filename"]
    return image, mask, filename


def extract_timestamp_from_filename(fname):
    """from paired_mask_0001_20181219043235_patch_25.pgm extract 2018-12-19 04:32:35"""
    m = FNAME_TS_RE.search(fname)
    if not m:
        return fname
    ts_str = m.group(1)
    try:
        return dt.strptime(ts_str, "%Y%m%d%H%M%S").strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return ts_str


def parse_bounds_image(example_proto):
    """Parses bounds TFRecord (tcl_norm, tcu_norm, filename); returns tcl and tcu in cm, each (256,256,1)"""
    feat = tf.io.parse_single_example(example_proto, {
        "tcl_norm": tf.io.FixedLenFeature([], tf.string),
        "tcu_norm": tf.io.FixedLenFeature([], tf.string),
        "filename": tf.io.FixedLenFeature([], tf.string),
    })
    tcl_norm = tf.reshape(tf.io.parse_tensor(feat["tcl_norm"], tf.float32), [*IMG_FULL, 1])
    tcu_norm = tf.reshape(tf.io.parse_tensor(feat["tcu_norm"], tf.float32), [*IMG_FULL, 1])
    return tcl_norm * TCL_SCALE, tcu_norm * TCU_SCALE


def augment_full_image(img, mask):
    combined = tf.concat([img, mask], axis=-1)
    combined = tf.cond(tf.random.uniform(()) > 0.5, lambda: tf.image.flip_left_right(combined), lambda: combined)
    combined = tf.cond(tf.random.uniform(()) > 0.5, lambda: tf.image.flip_up_down(combined), lambda: combined)
    k = tf.random.uniform((), 0, 4, dtype=tf.int32)
    combined = tf.image.rot90(combined, k)
    return combined[..., :N_CHANNELS], combined[..., N_CHANNELS:]


def cache_tfrecord_to_nvme(tfrecord_path, nvme_dir, split_name):
    cache_imgs = Path(nvme_dir) / f"{split_name}_imgs.npy"
    cache_masks = Path(nvme_dir) / f"{split_name}_masks.npy"
    cache_n = Path(nvme_dir) / f"{split_name}_n.txt"
    cache_fnames = Path(nvme_dir) / f"{split_name}_filenames.json"
    if cache_imgs.exists() and cache_masks.exists() and cache_n.exists() and cache_fnames.exists():
        print(f"  Loading {split_name} from NVMe cache...")
        n = int(cache_n.read_text().strip())
        imgs = np.load(str(cache_imgs),  mmap_mode='r')
        masks = np.load(str(cache_masks), mmap_mode='r')
        with open(cache_fnames) as f:
            filenames = json.load(f)
        print(f"  {split_name}: {n} images (mmap), {len(filenames)} filenames cached")
        return imgs, masks, filenames
    print(f" Streaming {split_name} TFRecord -> NVMe...")
    raw_ds = tf.data.TFRecordDataset(str(tfrecord_path), compression_type="GZIP")
    n = sum(1 for _ in raw_ds)
    imgs_mm = np.lib.format.open_memmap(str(cache_imgs),  mode='w+', dtype=np.float32, shape=(n, *IMG_FULL, N_CHANNELS))
    masks_mm = np.lib.format.open_memmap(str(cache_masks), mode='w+', dtype=np.float32, shape=(n, *IMG_FULL, 1))
    raw_ds = tf.data.TFRecordDataset(str(tfrecord_path), compression_type="GZIP")
    filenames = []
    for i, (img, msk, fname) in enumerate(raw_ds.map(parse_full_image)):
        imgs_mm[i] = img.numpy()
        masks_mm[i] = msk.numpy()
        filenames.append(fname.numpy().decode("utf-8"))
        if (i + 1) % 1000 == 0:
            print(f"    {split_name}: {i+1}/{n}")
    imgs_mm.flush()
    masks_mm.flush()
    del imgs_mm, masks_mm
    cache_n.write_text(str(n))
    with open(cache_fnames, "w") as f:
        json.dump(filenames, f)
    return (np.load(str(cache_imgs),  mmap_mode='r'), np.load(str(cache_masks), mmap_mode='r'), filenames)


def cache_timestamps_from_tfrecord(tfrecord_path, nvme_dir, split_name):
    """14-digit timestamps from filenames"""
    cache_ts = Path(nvme_dir) / f"{split_name}_timestamps.txt"
    if cache_ts.exists():
        print(f" Loading {split_name} timestamps from cache...")
        with open(cache_ts) as f:
            timestamps = [line.strip() for line in f if line.strip()]
        print(f"  {split_name}: {len(timestamps)} timestamps")
        return timestamps
    print(f" Extracting {split_name} timestamps from TFRecord...")
    timestamps = []
    raw_ds = tf.data.TFRecordDataset(str(tfrecord_path), compression_type="GZIP")
    for example in raw_ds:
        feat = tf.io.parse_single_example(example, {"filename": tf.io.FixedLenFeature([], tf.string)})
        fname = feat["filename"].numpy().decode("utf-8")
        match = re.search(r'(\d{14})', fname)
        timestamps.append(match.group(1) if match else "00000000000000")
    with open(cache_ts, "w") as f:
        f.write("\n".join(timestamps) + "\n")
    print(f"  {split_name}: extracted {len(timestamps)} timestamps")
    return timestamps


def assign_seasons(timestamps):
    """formation: Nov-Dec; peak: Jan-Mar; melt_onset: Apr-May"""
    months = np.array([int(ts[4:6]) for ts in timestamps], dtype=np.int32)

    def month_to_season(m):
        if m in (11, 12): return "formation"
        if m in (1, 2, 3): return "peak"
        if m in (4, 5): return "melt_onset"
        return "other"

    seasons = np.array([month_to_season(m) for m in months])
    season_names = ["formation", "peak", "melt_onset"]
    season_idx = {s: np.where(seasons == s)[0] for s in season_names if np.any(seasons == s)}
    print("\n Seasonal distribution of test set:")
    for s, idx in season_idx.items():
        print(f"    {s:12s}: {len(idx):4d} images  (months: {sorted(set(months[idx].tolist()))})")
    return months, seasons, season_idx


def assign_months(timestamps):
    months = np.array([int(ts[4:6]) for ts in timestamps], dtype=np.int32)
    month_names = {11: "Nov", 12: "Dec", 1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May"}
    month_idx = {}
    for m in sorted(set(months.tolist())):
        idx = np.where(months == m)[0]
        if len(idx) > 0:
            month_idx[month_names.get(m, f"M{m:02d}")] = idx
    return months, month_idx


def cache_bounds_to_nvme(bounds_tfrecord_path, nvme_dir, split_name):
    cache_lower = Path(nvme_dir) / f"{split_name}_lower_cm.npy"
    cache_upper = Path(nvme_dir) / f"{split_name}_upper_cm.npy"
    cache_n = Path(nvme_dir) / f"{split_name}_n.txt"
    if cache_lower.exists() and cache_upper.exists() and cache_n.exists():
        print(f" Loading {split_name} bounds from NVMe cache...")
        n = int(cache_n.read_text().strip())
        print(f"  {split_name}: {n} images (mmap, in cm)")
        return np.load(str(cache_lower), mmap_mode='r'), np.load(str(cache_upper), mmap_mode='r')
    print(f"  Streaming {split_name} bounds TFRecord -> NVMe (in cm)...")
    raw_ds = tf.data.TFRecordDataset(str(bounds_tfrecord_path), compression_type="GZIP")
    n = sum(1 for _ in raw_ds)
    lower_mm = np.lib.format.open_memmap(str(cache_lower), mode='w+', dtype=np.float32, shape=(n, *IMG_FULL, 1))
    upper_mm = np.lib.format.open_memmap(str(cache_upper), mode='w+', dtype=np.float32, shape=(n, *IMG_FULL, 1))
    raw_ds = tf.data.TFRecordDataset(str(bounds_tfrecord_path), compression_type="GZIP")
    for i, (lo_cm, up_cm) in enumerate(raw_ds.map(parse_bounds_image)):
        lower_mm[i] = lo_cm.numpy()
        upper_mm[i] = up_cm.numpy()
        if (i + 1) % 500 == 0:
            print(f" {split_name}: {i+1}/{n}")
    lower_mm.flush()
    upper_mm.flush()
    del lower_mm, upper_mm
    cache_n.write_text(str(n))
    return np.load(str(cache_lower), mmap_mode='r'), np.load(str(cache_upper), mmap_mode='r')


def split_test_by_timestamp(n_test, split_index=CQR_SPLIT_INDEX):
    """Chronological split of the test set for CQR: cal = indices 0..1306 (Nov 2019 - 5 Mar 2020),
    eval = indices 1307..end (Mar - May 2020)"""
    cal_idx = np.arange(0, split_index)
    eval_idx = np.arange(split_index, n_test)
    print(f"  Temporal split at index {split_index}: cal {len(cal_idx):,} images, eval {len(eval_idx):,} images")
    assert len(cal_idx) + len(eval_idx) == n_test
    return cal_idx, eval_idx


def compute_image_sampling_weights(masks_np, alpha=OVERSAMPLE_ALPHA):
    thick_thresh = 30.0 / MASK_SCALE
    weights = []
    for i in range(len(masks_np)):
        m = masks_np[i, :, :, 0]
        n_ice = float((m > ICE_MIN_NORM).sum())
        n_thick = float((m > thick_thresh).sum())
        weights.append(1.0 + alpha * (n_thick / n_ice) if n_ice > 0 else 1.0)
    weights = np.array(weights, dtype=np.float32)
    return weights / weights.sum()


def build_full_image_dataset(imgs_tf, masks_tf, masks_np_for_weights, seed):
    n = imgs_tf.shape[0]

    def fetch_from_ram(idx):
        return tf.gather(imgs_tf, idx), tf.gather(masks_tf, idx)

    sample_weights = compute_image_sampling_weights(masks_np_for_weights)
    rng = np.random.RandomState(seed)
    idx_pool = rng.choice(n, size=n * 4, replace=True, p=sample_weights).astype(np.int32)
    return (tf.data.Dataset.from_tensor_slices(idx_pool)
            .repeat()
            .shuffle(buffer_size=2000, seed=seed, reshuffle_each_iteration=True)
            .map(fetch_from_ram, num_parallel_calls=AUTOTUNE, deterministic=DETERMINISTIC_PIPELINE)
            .map(augment_full_image, num_parallel_calls=AUTOTUNE, deterministic=DETERMINISTIC_PIPELINE)
            .batch(BATCH_SIZE)
            .prefetch(AUTOTUNE))



def split_train_val(train_all_imgs, train_all_masks, train_filenames):
    """Validation subset = training-file scenes with IDs VAL_ID_MIN..VAL_ID_MAX"""
    assert len(train_filenames) == len(train_all_imgs), "Filename/array length mismatch, do not proceed"
    file_ids = np.array([int(FNAME_ID_RE.search(f).group(1)) for f in train_filenames])
    val_sel = (file_ids >= VAL_ID_MIN) & (file_ids <= VAL_ID_MAX)
    tr_imgs, tr_masks = train_all_imgs[~val_sel], train_all_masks[~val_sel]
    val_imgs, val_masks = train_all_imgs[val_sel], train_all_masks[val_sel]
    return tr_imgs, tr_masks, val_imgs, val_masks
