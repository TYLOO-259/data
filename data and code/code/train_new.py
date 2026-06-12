import os
import sys
import glob
import yaml
import numpy as np
import tensorflow as tf
from datetime import datetime
from pathlib import Path
import atexit
import inspect

# ---------------------------
# Configuration
# ---------------------------
DATA_ROOT = "/home/giswarelab/T_data/data/Road_new_wuZQ2_NEW"
PREPROCESS_SCRIPT = "yuchuli_new.py"
MODEL_MODULE_NAME = "RandLANet_new"
USE_SCF = False               # SCF encoder block
USE_MFP_NET = True            # MFP-Net multi-scale fusion
LOG_ROOT = "logs"
USE_TENSORBOARD = False

NUM_CLASSES = 8
LABEL_NAMES = ['road', 'arrow', 'lane_line', 'dashed', 'crosswalk', 'text', 'diamond', 'nature']

NS = [8192, 2048, 512, 128]
K = 16
NUM_LAYERS = 4
IN_FEATS = 6
IGNORE_INDEX = -1

LOGIT_ADJ_TRAINABLE = False
LOGIT_ADJ_TAU = 0.0

BATCH_SIZE = 8
EPOCHS = 50
LR_INIT = 1e-3
USE_ADAMW = False
WEIGHT_DECAY = 1e-3
SEED = 2025

CB_BETA = 0.999
RARE_CUTOFF_FRAC = 0.20
REPEAT_FACTOR = 32
WEIGHT_BOOST_IF_HAS_RARE = 1500
RARE_SET = {1, 2, 3, 4, 5, 6}

FOCAL_GAMMA = 2

NOISE_SCHED_MODE = "none"        # "none" | "linear" | "cosine"
NOISE_LOSS_WEIGHT_INIT = 1
NOISE_LOSS_WEIGHT_FINAL = 1
NOISE_CLASSES = [0]

PRINT_PREDDIST = True
PRINT_MODEL_SHAPES_ONCE = True
PRINT_EVERY_N_EPOCHS = 15

USE_MIXED_PRECISION = True
USE_PRIOR_BIAS_INIT = False
USE_CB_WEIGHT = False           # deprecated, use CLASS_WEIGHT_MODE instead
CLASS_WEIGHT_MODE = "CUSTOM"    # "NONE" | "IF" | "CB" | "CUSTOM"
CUSTOM_CLASS_WEIGHTS = [
    0.5,   # 0 road
    3.5,   # 1 arrow
    1.6,   # 2 lane_line
    2.2,   # 3 dashed
    2.2,   # 4 crosswalk
    4.2,   # 5 text
    5.0,   # 6 diamond
    0.6    # 7 nature
]

GRAD_CLIP_NORM = 1.0

np.set_printoptions(suppress=True, linewidth=200)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ---------------------------
# Dynamic noise weight scheduler
# ---------------------------
class DynamicNoiseWeightScheduler(tf.keras.callbacks.Callback):
    def __init__(self, total_epochs, mode="none",
                 init_w=1.0, final_w=1.0, noise_classes=NOISE_CLASSES):
        super().__init__()
        self.total_epochs = total_epochs
        self.mode = mode
        self.init_w = init_w
        self.final_w = final_w
        self.noise_classes = noise_classes
        self.cur_weight = init_w

    def get_weight(self, epoch):
        if self.mode == "none":
            return self.init_w
        progress = epoch / max(1, self.total_epochs - 1)
        if self.mode == "linear":
            return self.init_w + (self.final_w - self.init_w) * progress
        elif self.mode == "cosine":
            return self.final_w + 0.5 * (self.init_w - self.final_w) * (1 + np.cos(np.pi * progress))
        return self.init_w

    def on_epoch_begin(self, epoch, logs=None):
        self.cur_weight = self.get_weight(epoch)
        if epoch % PRINT_EVERY_N_EPOCHS == 0:
            print(f"[NoiseScheduler] epoch={epoch}, noise_weight={self.cur_weight:.4f}")

# ---------------------------
# Global statistics
# ---------------------------
def load_global_stats(data_root):
    yml_path = os.path.join(data_root, "labels.yaml")
    if os.path.isfile(yml_path):
        with open(yml_path, "r") as f:
            y = yaml.safe_load(f)
        gmean = np.asarray(y.get("global_mean"), dtype=np.float32)
        gstd = np.asarray(y.get("global_std"), dtype=np.float32)
        if gmean.shape == (3,) and gstd.shape == (3,):
            return gmean, gstd
    return np.array([3.32e+05, 4.14e+06, 71.0], dtype=np.float32), np.array([665.6, 1221.7, 17.2], dtype=np.float32)

GLOBAL_MEAN, GLOBAL_STD = load_global_stats(DATA_ROOT)

# ---------------------------
# File helpers
# ---------------------------
def list_ids(split_dir):
    return sorted([
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(split_dir, "velodyne", "*.npy"))
    ])

def has_all_files(split_dir, fid):
    try:
        _ = np.load(os.path.join(split_dir, "velodyne", f"{fid}.npy"))
        _ = np.load(os.path.join(split_dir, "labels", f"{fid}.npy"))
        for i in range(NUM_LAYERS):
            _ = np.load(os.path.join(split_dir, "xyz_layers", f"{fid}_layer{i}.npy"))
            _ = np.load(os.path.join(split_dir, "neigh_idx", f"{fid}_layer{i}.npy"))
            if i < NUM_LAYERS - 1:
                _ = np.load(os.path.join(split_dir, "sub_idx", f"{fid}_layer{i}.npy"))
                _ = np.load(os.path.join(split_dir, "interp_idx", f"{fid}_layer{i}.npy"))
        return True
    except Exception:
        return False

def normalize_labels(labels):
    labels = labels.astype(np.int32)
    valid = (labels >= 0) & (labels < NUM_CLASSES)
    return labels[valid]

def class_count_for_file(split_dir, fid):
    y = np.load(os.path.join(split_dir, "labels", f"{fid}.npy"))
    y = normalize_labels(y)
    y = y[y != IGNORE_INDEX]
    if y.size == 0:
        return np.zeros((NUM_CLASSES,), dtype=np.int64)
    return np.bincount(y.reshape(-1), minlength=NUM_CLASSES)

def scan_split(split_dir):
    ids_all = list_ids(split_dir)
    ids, total, invalid = [], np.zeros((NUM_CLASSES,), dtype=np.int64), 0
    for fid in ids_all:
        if not has_all_files(split_dir, fid):
            invalid += 1
            continue
        try:
            h = class_count_for_file(split_dir, fid)
            if h.sum() == 0:
                invalid += 1
                continue
            total += h
            ids.append(fid)
        except Exception:
            invalid += 1
    return ids, total, invalid

def pretty_counts(total):
    s = total.sum()
    lines = []
    for c in range(NUM_CLASSES):
        frac = (total[c] / s) if s > 0 else 0.0
        lines.append(f"    {c:<3d} | {int(total[c]):>10d} | {frac:7.4f}")
    return "\n".join(lines)

def compute_alpha_from_counts(total_counts, beta=CB_BETA, clip_range=(0.5, 10.0), mode='IF', scale=1.0):
    n = np.asarray(total_counts, dtype=np.float64)
    if n.size == 0:
        raise ValueError("total_counts is empty")
    if np.any(n < 0):
        raise ValueError("total_counts contains negative values")
    n_safe = np.clip(n, 1.0, None)

    if mode == 'CB':
        eff = 1.0 - np.power(beta, n_safe)
        with np.errstate(divide='ignore', invalid='ignore'):
            alpha = (1.0 - beta) / (eff + 1e-12)
    elif mode == 'IF':
        alpha = 1.0 / n_safe
    elif mode == 'NONE':
        alpha = np.ones_like(n_safe)
    else:
        raise ValueError("Unsupported mode for compute_alpha_from_counts")

    mean_before = alpha.mean()
    if mean_before <= 0 or not np.isfinite(mean_before):
        print("[WARN] alpha mean invalid, returning uniform weights")
        alpha = np.ones_like(alpha)
    else:
        alpha = alpha / (mean_before + 1e-12)

    alpha = alpha * float(scale)
    alpha = np.clip(alpha, clip_range[0], clip_range[1])
    alpha = alpha.astype(np.float32)

    if np.allclose(alpha, alpha[0], rtol=1e-6, atol=1e-6):
        print("[WARN] compute_alpha_from_counts -> all weights nearly identical")
        print("  total_counts:", n)
        print("  alpha (raw):", alpha)

    print("\n[Class Weights] computed:")
    for c, a in enumerate(alpha):
        print(f"  class {c} ({LABEL_NAMES[c]}): {a:.3f}")
    print("")
    return alpha

def compute_class_priors(total_counts):
    n = total_counts.astype(np.float64)
    prior = n / max(1.0, n.sum())
    prior = np.clip(prior, 1e-8, 1.0)
    return prior.astype(np.float32)

def make_weighted_epoch_ids(split_dir, ids, total_counts, repeat_factor=REPEAT_FACTOR):
    frac = total_counts / max(total_counts.sum(), 1)
    rare = [c for c in range(NUM_CLASSES) if frac[c] < RARE_CUTOFF_FRAC]
    weights = []
    for fid in ids:
        hist = class_count_for_file(split_dir, fid)
        has_rare = int(any(hist[c] > 0 for c in rare))
        w = 1.0 + (WEIGHT_BOOST_IF_HAS_RARE if has_rare else 0.0)
        weights.append(w)
    weights = np.asarray(weights, np.float64)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        weights = np.ones_like(weights)
    prob = weights / weights.sum()
    base_n = max(1, len(ids) * repeat_factor)
    sel = np.random.choice(len(ids), size=base_n, replace=True, p=prob)
    return [ids[i] for i in sel]

# ---------------------------
# Data augmentation
# ---------------------------
def sample_augmentation_params():
    params = {}
    params['rotate'] = np.random.uniform(0, 2*np.pi) if np.random.rand() < 0.5 else None
    params['scale'] = np.random.uniform(0.9, 1.1) if np.random.rand() < 0.5 else None
    params['shift'] = np.random.normal(0, 0.1, size=(1,3)).astype(np.float32) if np.random.rand() < 0.5 else None
    params['flip_x'] = (np.random.rand() < 0.99)
    params['color_jitter'] = (np.random.rand() < 0.99)
    params['color_noise_sigma'] = 0.02
    return params

def apply_transform_coords(xyz, params):
    x = xyz.copy()
    if params.get('rotate') is not None:
        theta = params['rotate']
        rot = np.array([[np.cos(theta), -np.sin(theta), 0],
                        [np.sin(theta),  np.cos(theta), 0],
                        [0, 0, 1]], dtype=np.float32)
        x = x @ rot.T
    if params.get('scale') is not None:
        x = x * params['scale']
    if params.get('shift') is not None:
        x = x + params['shift']
    if params.get('flip_x'):
        x[:, 0] = -x[:, 0]
    return x

def apply_color_augment(rgb, params):
    r = rgb.copy()
    if params.get('color_jitter'):
        r += np.random.normal(0, params.get('color_noise_sigma', 0.02), size=r.shape).astype(np.float32)
        r = np.clip(r, 0.0, 1.0)
    return r

def augment_pointcloud_consistent(xyz_layers, rgb, labels):
    params = sample_augmentation_params()
    xyz_layers_aug = [apply_transform_coords(x, params) for x in xyz_layers]
    rgb_aug = apply_color_augment(rgb, params)
    return xyz_layers_aug, rgb_aug, labels

# ---------------------------
# Dataset
# ---------------------------
def make_dataset(split, batch_size, shuffle=True):
    split_dir = os.path.join(DATA_ROOT, split)
    ids, total, invalid = scan_split(split_dir)

    steps_rough = max(1, len(ids)//max(1, batch_size))
    print(f"\n[SPLIT] {split}")
    print(f"  files={len(ids)}, steps/epoch≈{steps_rough}, invalid_files={invalid}")
    print("  class |    count    |  fraction")
    print(pretty_counts(total))
    print("-"*72)

    if len(ids) == 0:
        raise RuntimeError(f"[{split}] No valid samples found.")

    if split == "train":
        file_ids = make_weighted_epoch_ids(split_dir, ids, total)
    else:
        file_ids = ids

    def gen():
        for fid in file_ids:
            feats_raw = np.load(os.path.join(split_dir, "velodyne", f"{fid}.npy")).astype(np.float32)
            labels = np.load(os.path.join(split_dir, "labels", f"{fid}.npy")).astype(np.int32)

            xyz_list, neigh_list, sub_list, interp_list = [], [], [], []
            for i in range(NUM_LAYERS):
                xyz_i = np.load(os.path.join(split_dir, "xyz_layers", f"{fid}_layer{i}.npy")).astype(np.float32)
                assert xyz_i.shape == (NS[i], 3), f"[{fid}] xyz layer{i} {xyz_i.shape} != {(NS[i], 3)}"
                xyz_list.append(xyz_i)

                neigh_i = np.load(os.path.join(split_dir, "neigh_idx", f"{fid}_layer{i}.npy")).astype(np.int32)
                assert neigh_i.shape == (NS[i], K), f"[{fid}] neigh layer{i} {neigh_i.shape} != {(NS[i], K)}"
                neigh_list.append(neigh_i)

                if i < NUM_LAYERS - 1:
                    sub_i = np.load(os.path.join(split_dir, "sub_idx", f"{fid}_layer{i}.npy")).astype(np.int32)
                    assert sub_i.shape == (NS[i+1],), f"[{fid}] sub layer{i} {sub_i.shape} != {(NS[i+1],)}"
                    sub_list.append(sub_i)

                    interp_i = np.load(os.path.join(split_dir, "interp_idx", f"{fid}_layer{i}.npy")).astype(np.int32)
                    if interp_i.ndim == 1:
                        interp_i = interp_i.reshape(-1, 1)
                    assert interp_i.shape == (NS[i], 1), f"[{fid}] interp layer{i} {interp_i.shape} != {(NS[i], 1)}"
                    interp_list.append(interp_i)

            xyz0 = feats_raw[:, :3]
            rgb0 = feats_raw[:, 3:]
            xyz0 = (xyz0 - GLOBAL_MEAN) / (GLOBAL_STD + 1e-6)
            if rgb0.max() > 1.0:
                rgb0 = np.clip(rgb0 / 255.0, 0.0, 1.0)

            labels = normalize_labels(labels)

            if split == "train":
                xyz_list, rgb0, labels = augment_pointcloud_consistent(xyz_list, rgb0, labels)

            feats = np.hstack([xyz_list[0], rgb0]).astype(np.float32)

            yield (
                {
                    "xyz": tuple(xyz_list),
                    "features": feats,
                    "neigh_idx": tuple(neigh_list),
                    "sub_idx": tuple(sub_list),
                    "interp_idx": tuple(interp_list),
                },
                labels
            )

    output_signature = (
        {
            "xyz": tuple([tf.TensorSpec(shape=(NS[i], 3), dtype=tf.float32) for i in range(NUM_LAYERS)]),
            "features": tf.TensorSpec(shape=(NS[0], IN_FEATS), dtype=tf.float32),
            "neigh_idx": tuple([tf.TensorSpec(shape=(NS[i], K), dtype=tf.int32) for i in range(NUM_LAYERS)]),
            "sub_idx": tuple([tf.TensorSpec(shape=(NS[i+1],), dtype=tf.int32) for i in range(NUM_LAYERS-1)]),
            "interp_idx": tuple([tf.TensorSpec(shape=(NS[i], 1), dtype=tf.int32) for i in range(NUM_LAYERS-1)]),
        },
        tf.TensorSpec(shape=(NS[0],), dtype=tf.int32)
    )

    ds = tf.data.Dataset.from_generator(gen, output_signature=output_signature)
    if shuffle:
        ds = ds.shuffle(buffer_size=max(100, batch_size*8), reshuffle_each_iteration=True, seed=SEED)
    ds = ds.batch(batch_size, drop_remainder=False).prefetch(tf.data.AUTOTUNE)
    return ds, total

# ---------------------------
# Loss & Metric
# ---------------------------
class WeightedFocalSparseCELoss(tf.keras.losses.Loss):
    def __init__(self, alpha_vec, gamma=0.0, ignore_index=IGNORE_INDEX, name="weighted_focal_sce"):
        super().__init__(name=name, reduction=tf.keras.losses.Reduction.NONE)
        self.alpha = tf.constant(alpha_vec, dtype=tf.float32)
        self.gamma = float(gamma)
        self.ignore_index = int(ignore_index)
        self.sce = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True, reduction='none')

    def call(self, y_true, y_pred):
        mask = tf.not_equal(y_true, self.ignore_index)
        y_safe = tf.where(mask, y_true, tf.zeros_like(y_true))

        base = self.sce(y_safe, y_pred)
        base = tf.reshape(base, [-1])

        if self.gamma > 0.0:
            probs = tf.nn.softmax(y_pred, axis=-1)
            probs_flat = tf.reshape(probs, [-1, tf.shape(probs)[-1]])
            idx = tf.cast(tf.reshape(y_safe, [-1]), tf.int32)
            p_t = tf.reshape(tf.gather(probs_flat, idx, batch_dims=1), [-1])
            focal = tf.pow(1.0 - p_t + 1e-8, self.gamma)
            base = base * focal

        a = tf.gather(self.alpha, tf.cast(tf.reshape(y_safe, [-1]), tf.int32))
        loss = base * a

        mask_flat = tf.reshape(mask, [-1])
        loss = tf.where(mask_flat, loss, tf.zeros_like(loss))
        return loss

class AllMeanIoU(tf.keras.metrics.Metric):
    def __init__(self, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, name="all_miou", **kw):
        super().__init__(name=name, **kw)
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.conf = self.add_weight("conf", shape=(num_classes, num_classes), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true = tf.reshape(tf.cast(y_true, tf.int32), [-1])
        y_pred = tf.reshape(tf.argmax(y_pred, axis=-1, output_type=tf.int32), [-1])
        mask = tf.not_equal(y_true, self.ignore_index)
        y_true = tf.boolean_mask(y_true, mask)
        y_pred = tf.boolean_mask(y_pred, mask)
        conf = tf.math.confusion_matrix(y_true, y_pred, num_classes=self.num_classes, dtype=tf.float32)
        self.conf.assign_add(conf)

    def result(self):
        conf = self.conf
        tp = tf.linalg.tensor_diag_part(conf)
        fp = tf.reduce_sum(conf, axis=0) - tp
        fn = tf.reduce_sum(conf, axis=1) - tp
        denom = tp + fp + fn + 1e-6
        iou = tp / denom
        return tf.reduce_mean(iou)

    def reset_state(self):
        tf.keras.backend.set_value(self.conf, np.zeros((self.num_classes, self.num_classes), dtype=np.float32))

# ---------------------------
# Per-class metrics callback
# ---------------------------
class PerClassMetrics(tf.keras.callbacks.Callback):
    def __init__(self, val_dataset, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, max_batches=None):
        super().__init__()
        self.val_dataset = val_dataset
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.max_batches = max_batches

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        y_true_all, y_pred_all = [], []
        pred_hist = np.zeros((self.num_classes,), dtype=np.float64)
        total_cnt = 0
        batches = 0
        for x, y_true in self.val_dataset:
            logits = self.model(x, training=False)
            y_pred = tf.argmax(logits, axis=-1).numpy().reshape(-1)
            y_true = y_true.numpy().reshape(-1)
            mask = y_true != self.ignore_index
            y_true = y_true[mask]
            y_pred = y_pred[mask]
            if y_true.size == 0:
                continue
            y_true_all.append(y_true)
            y_pred_all.append(y_pred)
            pred_hist += np.bincount(y_pred, minlength=self.num_classes)
            total_cnt += len(y_pred)
            batches += 1
            if self.max_batches and batches >= self.max_batches:
                break
        if not y_true_all:
            return
        y_true_all = np.concatenate(y_true_all)
        y_pred_all = np.concatenate(y_pred_all)
        ious = []
        for c in range(self.num_classes):
            tp = np.sum((y_true_all == c) & (y_pred_all == c))
            fp = np.sum((y_true_all != c) & (y_pred_all == c))
            fn = np.sum((y_true_all == c) & (y_pred_all != c))
            denom = tp + fp + fn
            iou_c = tp / denom if denom > 0 else 0.0
            ious.append(iou_c)
            logs[f"iou_c{c}"] = iou_c
        miou = float(np.mean(ious))
        logs["val_miou"] = miou

        if PRINT_PREDDIST:
            pred_dist = pred_hist / max(1, total_cnt)
            dist_str = " ".join([f"c{c}:{pred_dist[c]:.3f}" for c in range(self.num_classes)])
            print(f"\n[PerClass] PredDist {{{dist_str}}}")
        iou_str = " ".join([f"c{c}:{ious[c]:.3f}" for c in range(self.num_classes)])
        print(f"[PerClass] mIoU(all)={miou:.3f} | IoU{{{iou_str}}}")

# ---------------------------
# Model building
# ---------------------------
try:
    from RandLANet_new import RandLANetComplete
except Exception as e:
    raise ImportError("Cannot import RandLANet_new.RandLANetComplete: " + str(e))

class AdditiveLogitBias(tf.keras.layers.Layer):
    def __init__(self, bias_vec, trainable_bias=False, name="logit_adjust"):
        super().__init__(name=name)
        bias_arr = np.asarray(bias_vec, dtype=np.float32).reshape(1, 1, -1)
        self.trainable_bias = bool(trainable_bias)
        self.bias = self.add_weight(
            name="bias", shape=bias_arr.shape,
            initializer=tf.keras.initializers.Constant(bias_arr),
            trainable=self.trainable_bias
        )
    def call(self, logits):
        return logits + self.bias

def build_model():
    class Cfg:
        pass
    cfg = Cfg()
    cfg.num_layers = NUM_LAYERS
    cfg.d_out = [32, 64, 128, 256]
    cfg.num_classes = NUM_CLASSES
    cfg.in_features_dim = IN_FEATS
    cfg.dropout_rate = 0.5
    cfg.use_scf = USE_SCF
    cfg.use_gam = False
    cfg.gam_mode = "both"
    cfg.conv_type = "edgeconv"
    cfg.use_sdfm = False
    cfg.use_dualstream = False
    cfg.use_mfp_net = USE_MFP_NET

    print("\n[MODEL SWITCHES]")
    print(f"  USE_SCF        : {'ON' if cfg.use_scf else 'OFF'}")
    print(f"  USE_GAM        : {'ON' if cfg.use_gam else 'OFF'}")
    print(f"  GAM_MODE       : {cfg.gam_mode}")
    print(f"  CONV_TYPE      : {cfg.conv_type}")
    print(f"  USE_SDFM       : {'ON' if cfg.use_sdfm else 'OFF'}")
    print(f"  USE_DUALSTREAM : {'ON' if cfg.use_dualstream else 'OFF'}")
    print(f"  USE_MFP_NET    : {'ON' if cfg.use_mfp_net else 'OFF'}")
    print("")
    return RandLANetComplete(cfg)

def try_init_classifier_bias_with_prior(model, prior_log):
    try:
        prior_vec = prior_log.numpy().reshape(-1)
        for lyr in model.layers[::-1]:
            if isinstance(lyr, tf.keras.layers.Conv2D) and getattr(lyr, 'filters', None) == NUM_CLASSES:
                w = lyr.get_weights()
                if len(w) == 2:
                    kernel, bias = w
                    lyr.set_weights([kernel, prior_vec])
                    print("[INIT] fc3 bias set by log-prior.")
                    return True
        for lyr in model.layers[::-1]:
            if isinstance(lyr, tf.keras.layers.Dense) and getattr(lyr, 'units', None) == NUM_CLASSES:
                w = lyr.get_weights()
                if len(w) == 2:
                    kernel, bias = w
                    lyr.set_weights([kernel, prior_vec])
                    print("[INIT] Dense classifier bias set by log-prior.")
                    return True
    except Exception as e:
        print("[INIT] classifier bias init skipped:", e)
    return False

# ---------------------------
# Optimizer factory
# ---------------------------
def _create_optimizer():
    if USE_ADAMW:
        AdamW = getattr(tf.keras.optimizers, "AdamW", None)
        if AdamW is None:
            exp = getattr(tf.keras.optimizers, "experimental", None)
            AdamW = getattr(exp, "AdamW", None) if exp is not None else None
        if AdamW is None:
            print("[WARN] AdamW not available, falling back to Adam.")
            return tf.keras.optimizers.Adam(learning_rate=LR_INIT, clipnorm=GRAD_CLIP_NORM)
        return AdamW(learning_rate=LR_INIT, weight_decay=WEIGHT_DECAY, clipnorm=GRAD_CLIP_NORM)
    return tf.keras.optimizers.Adam(learning_rate=LR_INIT, clipnorm=GRAD_CLIP_NORM)

def compile_model(model, alpha_vec, class_prior, noise_scheduler,
                  tau=LOGIT_ADJ_TAU, trainable_bias=LOGIT_ADJ_TRAINABLE):
    bias = -tau * np.log(class_prior + 1e-12)

    inp = {
        "xyz": [tf.keras.Input(shape=(NS[i], 3), dtype=tf.float32) for i in range(NUM_LAYERS)],
        "features": tf.keras.Input(shape=(NS[0], IN_FEATS), dtype=tf.float32),
        "neigh_idx": [tf.keras.Input(shape=(NS[i], K), dtype=tf.int32) for i in range(NUM_LAYERS)],
        "sub_idx": [tf.keras.Input(shape=(NS[i+1],), dtype=tf.int32) for i in range(NUM_LAYERS-1)],
        "interp_idx": [tf.keras.Input(shape=(NS[i], 1), dtype=tf.int32) for i in range(NUM_LAYERS-1)],
    }
    logits = model(inp)
    logits = AdditiveLogitBias(bias_vec=bias, trainable_bias=trainable_bias)(logits)
    adj_model = tf.keras.Model(inputs=inp, outputs=logits, name="RandLANet_with_LA")

    base_loss = WeightedFocalSparseCELoss(alpha_vec=alpha_vec, gamma=FOCAL_GAMMA, ignore_index=IGNORE_INDEX)

    @tf.function
    def loss_fn(y_true, y_pred):
        mask = tf.not_equal(y_true, IGNORE_INDEX)
        y_safe = tf.where(mask, y_true, tf.zeros_like(y_true))
        base = base_loss(y_safe, y_pred)

        noise_w = tf.constant(noise_scheduler.cur_weight, dtype=tf.float32)
        y_flat = tf.reshape(y_safe, [-1])
        noise_classes_tensor = tf.constant(noise_scheduler.noise_classes, dtype=tf.int32)
        noise_mask = tf.reduce_any(
            tf.equal(y_flat[:, None], noise_classes_tensor[None, :]), axis=1
        )
        base = tf.where(noise_mask, base * noise_w, base)

        mask_flat = tf.reshape(mask, [-1])
        base = tf.where(mask_flat, base, tf.zeros_like(base))
        return tf.reduce_mean(base)

    opt = _create_optimizer()
    print("[OPT] optimizer type:", type(opt).__name__)
    print("[OPT] learning_rate:", float(tf.keras.backend.get_value(opt.learning_rate)))
    if hasattr(opt, "weight_decay"):
        print("[OPT] weight_decay:", float(tf.keras.backend.get_value(opt.weight_decay)))
    print("[OPT] AdamW enabled" if "AdamW" in type(opt).__name__ else "[OPT] AdamW NOT enabled")

    adj_model.compile(
        optimizer=opt,
        loss=loss_fn,
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="acc"),
            AllMeanIoU(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, name="all_miou")
        ]
    )
    return adj_model, loss_fn

# ---------------------------
# Logging utilities
# ---------------------------
class _TeeStdout:
    def __init__(self, console_stream, file_stream):
        self.console = console_stream
        self.file = file_stream
    def write(self, s):
        try:
            self.console.write(s)
        except Exception:
            pass
        try:
            self.file.write(s)
        except Exception:
            pass
    def flush(self):
        try:
            self.console.flush()
        except Exception:
            pass
        try:
            self.file.flush()
        except Exception:
            pass
    def isatty(self):
        try:
            return self.console.isatty()
        except Exception:
            return False

def _make_run_dir(root=LOG_ROOT):
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(root, run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir

def _save_config_snapshot_yaml(path):
    snapshot = {
        "run_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "cwd": os.getcwd(),
        "script": Path(__file__).name if "__file__" in globals() else None,
        "DATA_ROOT": DATA_ROOT,
        "BATCH_SIZE": BATCH_SIZE,
        "EPOCHS": EPOCHS,
        "LR_INIT": LR_INIT,
        "USE_ADAMW": USE_ADAMW,
        "WEIGHT_DECAY": WEIGHT_DECAY,
        "SEED": SEED,
        "MODEL_MODULE_NAME": MODEL_MODULE_NAME,
        "USE_SCF": USE_SCF,
        "USE_MFP_NET": USE_MFP_NET,
        "NS": NS,
        "K": K,
        "NUM_CLASSES": NUM_CLASSES,
        "IGNORE_INDEX": IGNORE_INDEX,
        "CLASS_WEIGHT_MODE": CLASS_WEIGHT_MODE,
        "CUSTOM_CLASS_WEIGHTS": CUSTOM_CLASS_WEIGHTS,
        "NOISE_SCHED_MODE": NOISE_SCHED_MODE,
        "NOISE_INIT_WEIGHT": NOISE_LOSS_WEIGHT_INIT,
        "NOISE_FINAL_WEIGHT": NOISE_LOSS_WEIGHT_FINAL,
        "NOISE_CLASSES": NOISE_CLASSES,
        "PRINT_EVERY_N_EPOCHS": PRINT_EVERY_N_EPOCHS,
        "LOGIT_ADJ_TRAINABLE": LOGIT_ADJ_TRAINABLE,
        "LOGIT_ADJ_TAU": LOGIT_ADJ_TAU,
        "LOG_ROOT": LOG_ROOT,
        "USE_TENSORBOARD": USE_TENSORBOARD,
    }
    try:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(snapshot, f, allow_unicode=True, sort_keys=False)
    except Exception:
        with open(path, "w", encoding="utf-8") as f:
            for k, v in snapshot.items():
                f.write(f"{k}: {v}\n")

# ---------------------------
# Main training loop
# ---------------------------
def train():
    run_dir = _make_run_dir()
    train_log_path = os.path.join(run_dir, "train.log")
    metrics_csv_path = os.path.join(run_dir, "metrics.csv")
    config_yaml_path = os.path.join(run_dir, "config_snapshot.yaml")
    tb_dir = os.path.join(run_dir, "tensorboard")
    os.makedirs(run_dir, exist_ok=True)

    _save_config_snapshot_yaml(config_yaml_path)

    _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
    _log_f = open(train_log_path, "a", encoding="utf-8")
    sys.stdout = _TeeStdout(_orig_stdout, _log_f)
    sys.stderr = _TeeStdout(_orig_stderr, _log_f)

    def _cleanup_logging():
        try:
            sys.stdout = _orig_stdout
            sys.stderr = _orig_stderr
        except Exception:
            pass
        try:
            _log_f.close()
        except Exception:
            pass
    atexit.register(_cleanup_logging)

    print(f"[RUN] run_dir = {run_dir}")
    print(f"[RUN] train.log = {train_log_path}")
    print(f"[RUN] metrics.csv = {metrics_csv_path}")
    print(f"[RUN] config_snapshot.yaml = {config_yaml_path}")
    if USE_TENSORBOARD:
        print(f"[RUN] tensorboard_dir = {tb_dir}")

    train_ds, train_counts = make_dataset("train", BATCH_SIZE, shuffle=True)
    val_ds, val_counts = make_dataset("val", BATCH_SIZE, shuffle=False)
    test_ds, test_counts = make_dataset("test", BATCH_SIZE, shuffle=False)

    print("\n[DEBUG] --- Class counts ---")
    print(f"train_counts: {train_counts}")
    print(f"sum={train_counts.sum()}, min={train_counts.min()}, max={train_counts.max()}")

    if CLASS_WEIGHT_MODE == "CUSTOM":
        alpha = np.asarray(CUSTOM_CLASS_WEIGHTS, dtype=np.float32)
        if alpha.shape[0] != NUM_CLASSES:
            raise ValueError(f"CUSTOM_CLASS_WEIGHTS length {alpha.shape[0]} != {NUM_CLASSES}")
        print("[INFO] Using CUSTOM class weights:", alpha)
    elif CLASS_WEIGHT_MODE in ("IF", "CB", "NONE"):
        alpha = compute_alpha_from_counts(
            train_counts, beta=CB_BETA, mode=CLASS_WEIGHT_MODE,
            clip_range=(0.5, 5.0), scale=1.0
        )
        print(f"[INFO] Using {CLASS_WEIGHT_MODE} class weights:", alpha)
    else:
        raise ValueError(f"Unknown CLASS_WEIGHT_MODE='{CLASS_WEIGHT_MODE}'")

    priors = compute_class_priors(train_counts)

    model = build_model()

    print("[RUN CONFIG]")
    print(f"  USE_SCF             = {USE_SCF}")
    print(f"  USE_MFP_NET         = {USE_MFP_NET}")
    print(f"  LOGIT_ADJ_TRAINABLE = {LOGIT_ADJ_TRAINABLE}")
    print(f"  LOGIT_ADJ_TAU       = {LOGIT_ADJ_TAU}")
    print(f"  CLASS_WEIGHT_MODE   = {CLASS_WEIGHT_MODE}")
    print(f"  USE_ADAMW           = {USE_ADAMW}\n")

    noise_sched = DynamicNoiseWeightScheduler(
        total_epochs=EPOCHS, mode=NOISE_SCHED_MODE,
        init_w=NOISE_LOSS_WEIGHT_INIT, final_w=NOISE_LOSS_WEIGHT_FINAL,
        noise_classes=NOISE_CLASSES
    )

    model, loss_fn = compile_model(model, alpha_vec=alpha, class_prior=priors, noise_scheduler=noise_sched)

    callbacks = [
        noise_sched,
        PerClassMetrics(val_ds, num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX, max_batches=None),
        tf.keras.callbacks.ModelCheckpoint(
            "best_model", monitor="val_all_miou", mode="max",
            save_best_only=True, save_weights_only=False, save_format="tf"
        ),
        tf.keras.callbacks.CSVLogger(metrics_csv_path, append=True),
    ]
    if USE_TENSORBOARD:
        callbacks.append(tf.keras.callbacks.TensorBoard(log_dir=tb_dir, update_freq="epoch"))

    history = model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks)
    model.save("final_model_all")

    best_model = tf.keras.models.load_model(
        "best_model",
        custom_objects={"AllMeanIoU": AllMeanIoU, "loss_fn": loss_fn}
    )
    test_ret = best_model.evaluate(test_ds, return_dict=True)
    print(f"[TEST] loss={test_ret['loss']:.4f}, acc={test_ret['acc']:.4f}, mIoU={test_ret['all_miou']:.4f}")

if __name__ == "__main__":
    try:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            for g in gpus:
                tf.config.experimental.set_memory_growth(g, True)
    except Exception as e:
        print("GPU setup warning:", e)
    train()
```