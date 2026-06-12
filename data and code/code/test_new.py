python test_new.py --split test --files scene38 --export_world --raw_extra

import os
import re
import glob
import numpy as np
import tensorflow as tf
import laspy
import argparse
from scipy.spatial import cKDTree

# =========================================
# Path configuration (keep same as original)
# =========================================
DATA_ROOT  = "/home/giswarelab/T_data/data/Road_new_wuZQ2_NEW"
MODEL_PATH = "/home/giswarelab/T_data/data/model_all/final_model_all_randla_gam_mfp_adw"


# Original scene txt root directory (for iou_mode=nn)
# In your preprocessing script RAW_DATA_PATH = "/home/giswarelab/T_data/data/newdata"
RAW_SCENE_ROOT = "/home/giswarelab/PointNAT-main/SY1"
'8,19,31,36,37'
NUM_CLASSES = 8
LABEL_NAMES = ['road','arrow','lane_line','dashed','crosswalk','text','diamond','nature']
NUM_LAYERS = 4
IN_FEATS = 6
IGNORE_INDEX = -1
# =========================================
# ★★ Duplicate block filtering switch (not via command line) ★★
#   "orig" : keep only original blocks (scene36_0)
#   "dup"  : keep only duplicated blocks (scene36_aug1_0 ...)
#   "both" : keep both original and duplicated
# =========================================
DUP_BLOCK_MODE = "orig"   # <-- you only need to change this line

# =========================================
# Utility functions
# =========================================
def list_ids(split_dir):
    """Return all block ids under split/velodyne"""
    return sorted([
        os.path.splitext(os.path.basename(p))[0]
        for p in glob.glob(os.path.join(split_dir, "velodyne", "*.npy"))
    ])


def is_dup_block(fid: str) -> bool:
    return ("_aug" in fid)  # compatible with aug1/aug2...


def filter_by_dup_mode(fids, mode):
    mode = str(mode).lower()
    if mode == "both":
        return fids
    elif mode == "orig":
        return [f for f in fids if not is_dup_block(f)]
    elif mode == "dup":
        return [f for f in fids if is_dup_block(f)]
    else:
        raise ValueError(f"[ERR] DUP_BLOCK_MODE must be 'orig'/'dup'/'both', got {mode}")


def resolve_requested_files(split_dir, requested):
    """
    Supports:
      - scene36
      - scene36_0
    And decides whether to include duplicated blocks according to DUP_BLOCK_MODE
    """
    all_files = list_ids(split_dir)
    resolved = []

    for req in requested:
        if req in all_files:
            resolved.append(req)
        else:
            matched = [x for x in all_files if x.startswith(req + "_")]
            if matched:
                print(f"[INFO] {req} matched {len(matched)} blocks (before filtering)")
                resolved.extend(matched)
            else:
                print(f"[WARN] No match found: {req}")

    # deduplicate + sort
    resolved = sorted(set(resolved))

    # ===============================
    # ★★ Duplicate block filtering logic ★★
    # ===============================
    def is_dup_block(fid: str) -> bool:
        # duplicated block naming: scene36_aug1_0 / scene36_aug2_3 ...
        return "_aug" in fid

    if DUP_BLOCK_MODE == "orig":
        resolved = [f for f in resolved if not is_dup_block(f)]
    elif DUP_BLOCK_MODE == "dup":
        resolved = [f for f in resolved if is_dup_block(f)]
    elif DUP_BLOCK_MODE == "both":
        pass
    else:
        raise ValueError(
            f"[ERR] DUP_BLOCK_MODE must be 'orig'/'dup'/'both', currently {DUP_BLOCK_MODE}"
        )

    print(f"[INFO] Final test blocks: {len(resolved)} (DUP_BLOCK_MODE={DUP_BLOCK_MODE})")
    return resolved



def normalize_labels(labels):
    """
    Unify to 0~7, illegal as IGNORE_INDEX
    Compatible with 1~8 (subtract 1)
    """
    labels = labels.astype(np.int32).reshape(-1)
    if labels.size > 0 and labels.min() >= 1 and labels.max() <= 8:
        labels = labels - 1
    mask = (labels >= 0) & (labels < NUM_CLASSES)
    return np.where(mask, labels, IGNORE_INDEX)


# =========================================
# ✅ LAS write (strictly aligned with export_xyz_layers_to_las.py)
# =========================================
def choose_scale_offset(xyz, decimals):
    scale = 10 ** (-decimals)
    offset = xyz.min(axis=0)
    return (scale, scale, scale), tuple(offset.tolist())


def write_las_aligned(
    out_path: str,
    xyz: np.ndarray,
    pred: np.ndarray,
    scale_decimals: int = 6,
    add_raw_extra: bool = True,
    raw_dtype=np.float64,
):
    """
    Same as export_xyz_layers_to_las.py:
    - point_format=1, version=1.2
    - scales = (10^-decimals,)*3
    - offsets = xyz.min(axis=0)
    - classification = pred
    - extra bytes: x_raw/y_raw/z_raw (optional)
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    pred = np.asarray(pred).reshape(-1)

    header = laspy.LasHeader(point_format=1, version="1.2")
    scales, offsets = choose_scale_offset(xyz, scale_decimals)
    header.scales = scales
    header.offsets = offsets

    if add_raw_extra:
        header.add_extra_dim(laspy.ExtraBytesParams("x_raw", raw_dtype))
        header.add_extra_dim(laspy.ExtraBytesParams("y_raw", raw_dtype))
        header.add_extra_dim(laspy.ExtraBytesParams("z_raw", raw_dtype))

    las = laspy.LasData(header)
    las.x, las.y, las.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    las.classification = np.clip(pred, 0, 255).astype(np.uint8)

    if add_raw_extra:
        las["x_raw"] = xyz[:, 0].astype(raw_dtype)
        las["y_raw"] = xyz[:, 1].astype(raw_dtype)
        las["z_raw"] = xyz[:, 2].astype(raw_dtype)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    las.write(out_path)

    print(f"\n[INFO] Saved LAS: {out_path}")
    print(f"[INFO] LAS scales : {header.scales}")
    print(f"[INFO] LAS offsets: {header.offsets}")


# =========================================
# IoU computation (two modes)
# =========================================
def compute_ious(pred, gt):
    """IGNORE_INDEX in gt is ignored"""
    pred = np.asarray(pred).reshape(-1)
    gt = np.asarray(gt).reshape(-1)

    valid = (gt != IGNORE_INDEX)
    pred = pred[valid]
    gt = gt[valid]

    eps = 1e-6
    ious = []
    for c in range(NUM_CLASSES):
        p = (pred == c)
        t = (gt == c)
        inter = np.sum(p & t)
        union = np.sum(p | t)
        ious.append(inter / (union + eps))
    return np.array(ious, dtype=np.float64)


_scene_cache = {}  # scene_name -> (xyz_ref, label_ref)


def _fid_to_scene_name(fid: str) -> str:
    """
    Derive scene name from block id (compatible with scene36_0 / scene36_aug1_0)
    Rule: remove last _blockid; then remove _aug\d+
    """
    # remove last _number
    m = re.match(r"^(.*)_(\d+)$", fid)
    base = m.group(1) if m else fid

    # remove _aug\d+
    base = re.sub(r"_aug\d+$", "", base)
    return base  # e.g. scene36


def load_scene_txt(scene_name: str):
    """
    Read original scene txt: columns = x y z r g b label (as in your preprocessing script)
    Return xyz_ref(M,3), label_ref(M,)
    """
    if scene_name in _scene_cache:
        return _scene_cache[scene_name]

    path = os.path.join(RAW_SCENE_ROOT, f"{scene_name}.txt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"[ERR] iou_mode=nn requires original ground truth point set, but not found: {path}")

    data = np.loadtxt(path)
    xyz = data[:, :3].astype(np.float64)
    lab = data[:, -1].astype(np.int32)
    lab = normalize_labels(lab)

    _scene_cache[scene_name] = (xyz, lab)
    print(f"[INFO] Loaded raw scene txt for NN-IoU: {path}  points={xyz.shape[0]}")
    return xyz, lab


def nn_align_gt_for_points(xyz_pred, fid_list, shift_origin=None):
    """
    Align predicted points xyz_pred to original scene txt ground truth point set:
    - For each block's points, build KDTree on its scene and do nearest neighbor
    - Return gt_nn of same length as xyz_pred
    Note: If you are computing with SHIFT coordinates, pass shift_origin to also shift ref points
    """
    xyz_pred = np.asarray(xyz_pred, dtype=np.float64)
    gt_all = np.empty((xyz_pred.shape[0],), dtype=np.int32)

    # Need to know which fid (block) each point comes from, so loop over blocks
    # External code ensures xyz_pred is concatenated in order of fid: all_xyz_raw.append(xyz_raw)
    offset = 0
    for fid in fid_list:
        # points in this block = number in velodyne (8192)
        # directly read velodyne file to get N
        # (no need to reload xyz_pred slice)
        vel_path = os.path.join(DATA_ROOT, args.split, "velodyne", f"{fid}.npy")  # args is in main
        n = np.load(vel_path).shape[0]

        xyz_blk = xyz_pred[offset:offset+n]

        scene_name = _fid_to_scene_name(fid)
        xyz_ref, lab_ref = load_scene_txt(scene_name)

        # If using SHIFT coordinates for nn-iou, shift ref points as well
        if shift_origin is not None:
            xyz_ref_use = xyz_ref - shift_origin.reshape(1, 3)
        else:
            xyz_ref_use = xyz_ref

        tree = cKDTree(xyz_ref_use)
        _, nn = tree.query(xyz_blk, k=1)
        gt_all[offset:offset+n] = lab_ref[nn]

        offset += n

    return gt_all


# =========================================
# Main test logic (keep your original functionality: IoU/debug saving/world+shift selection)
# =========================================
def test(split, files, export_world, export_shift, raw_extra, raw_dtype_str,
         out_prefix, scale_decimals, iou_mode, nn_use_shift_coords):
    split_dir = os.path.join(DATA_ROOT, split)

    if files is None:
        selected_ids = list_ids(split_dir)
    else:
        selected_ids = resolve_requested_files(split_dir, files)

    print(f"[TEST] Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    all_xyz_raw = []
    all_pred = []
    all_true = []

    raw_dtype = np.float32 if raw_dtype_str == "float32" else np.float64

    # =========================================
    # Iterate over blocks (keep original reading/inference logic)
    # =========================================
    for fid in selected_ids:
        vel_path = os.path.join(split_dir, "velodyne", f"{fid}.npy")
        lab_path = os.path.join(split_dir, "labels",   f"{fid}.npy")

        feats_raw = np.load(vel_path)
        xyz_raw = feats_raw[:, :3].astype(np.float64)   # world (from velodyne)
        labels = normalize_labels(np.load(lab_path))

        # -------- 2) RandLA-Net multi-layer input --------
        xyz_layers, neigh_layers, sub_layers, interp_layers = [], [], [], []
        for i in range(NUM_LAYERS):
            xyz_i = np.load(os.path.join(split_dir, "xyz_layers", f"{fid}_layer{i}.npy")).astype(np.float32)
            neigh_i = np.load(os.path.join(split_dir, "neigh_idx",  f"{fid}_layer{i}.npy")).astype(np.int32)
            xyz_layers.append(xyz_i)
            neigh_layers.append(neigh_i)

            if i < NUM_LAYERS - 1:
                s = np.load(os.path.join(split_dir, "sub_idx",    f"{fid}_layer{i}.npy")).astype(np.int32)
                I = np.load(os.path.join(split_dir, "interp_idx", f"{fid}_layer{i}.npy")).astype(np.int32)
                if I.ndim == 1:
                    I = I.reshape(-1, 1)
                sub_layers.append(s)
                interp_layers.append(I)

        # -------------------------------------------------
        # ✅ features: xyz_layers[0] + RGB (aligned with training)
        # -------------------------------------------------
        rgb_raw = feats_raw[:, 3:6].astype(np.float32)  # only 3 channels
        if rgb_raw.size > 0 and rgb_raw.max() > 1.0:
            rgb_raw = np.clip(rgb_raw / 255.0, 0.0, 1.0)

        feats = np.hstack([xyz_layers[0], rgb_raw]).astype(np.float32)  # (N,6)

        if feats.shape[1] != IN_FEATS:
            raise ValueError(f"[ERR] features dim mismatch: got {feats.shape[1]}, expected {IN_FEATS}.")

        batch_input = {
            "xyz":        [x[np.newaxis, ...] for x in xyz_layers],
            "features":   feats[np.newaxis, ...],
            "neigh_idx":  [n[np.newaxis, ...] for n in neigh_layers],
            "sub_idx":    [s[np.newaxis, ...] for s in sub_layers],
            "interp_idx": [I[np.newaxis, ...] for I in interp_layers],
        }

        logits = model(batch_input, training=False).numpy()
        pred = np.argmax(logits, axis=-1).reshape(-1)

        all_xyz_raw.append(xyz_raw)
        all_pred.append(pred)
        all_true.append(labels)

    # =========================================
    # Concatenate results (keep)
    # =========================================
    xyz_all  = np.concatenate(all_xyz_raw, axis=0)
    pred_all = np.concatenate(all_pred, axis=0)
    true_all = np.concatenate(all_true, axis=0)

    # =====================================================
    # [Debug] Save xyz before writing LAS (keep)
    # =====================================================
    debug_xyz_path = os.path.join(split_dir, "debug_xyz_before_write.npy")
    np.save(debug_xyz_path, xyz_all.astype(np.float64))
    print(f"[DEBUG] Saved xyz before LAS write to: {debug_xyz_path}")

    # =========================================
    # IoU / mIoU (two modes)
    # =========================================
    if iou_mode == "index":
        # original strictest: same points same order
        ious = compute_ious(pred_all, true_all)

    elif iou_mode == "nn":
        # nearest neighbor alignment: tolerates small coordinate shift / point set misalignment
        # optional: use SHIFT coordinates for nearest neighbor (if you are comparing under SHIFT)
        shift_origin = None
        if nn_use_shift_coords:
            shift_origin = xyz_all.min(axis=0)

        # per-block alignment to original scene txt ground truth point set
        gt_nn = nn_align_gt_for_points(xyz_all, selected_ids, shift_origin=shift_origin)
        ious = compute_ious(pred_all, gt_nn)

    else:
        raise ValueError("[ERR] iou_mode must be 'index' or 'nn'")

    print("\n[INFO] Per-class IoU:")
    for c in range(NUM_CLASSES):
        print(f"  Class {c} ({LABEL_NAMES[c]}): {ious[c]:.4f}")
    print(f"\n[INFO] mean IoU = {np.mean(ious):.4f}   (iou_mode={iou_mode})")

    # =========================================
    # ✅ Output LAS (keep world/shift functionality, but writing aligned)
    # =========================================
    if export_world:
        out_las_world = os.path.join(split_dir, f"{out_prefix}_WORLD.las")
        write_las_aligned(
            out_path=out_las_world,
            xyz=xyz_all,
            pred=pred_all,
            scale_decimals=scale_decimals,
            add_raw_extra=raw_extra,
            raw_dtype=raw_dtype,
        )

    if export_shift:
        shift_origin = xyz_all.min(axis=0)
        xyz_shift = xyz_all - shift_origin

        out_las_shift = os.path.join(split_dir, f"{out_prefix}_SHIFT.las")
        write_las_aligned(
            out_path=out_las_shift,
            xyz=xyz_shift,
            pred=pred_all,
            scale_decimals=scale_decimals,
            add_raw_extra=raw_extra,
            raw_dtype=raw_dtype,
        )

        print("\n[INFO] SHIFT origin (add back to recover world):", shift_origin)

    print("\n[TEST DONE]")


# =========================================
# CLI (keep original calling style and default behavior)
# =========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="test",
                        choices=["train","val","test"])
    parser.add_argument("--files", nargs="+", default=None,
                        help="scene36 or scene36_0 form")

    parser.add_argument("--export_world", action="store_true",
                        help="Export world coordinate LAS (no shift)")
    parser.add_argument("--export_shift", action="store_true",
                        help="Export SHIFT coordinate LAS (for visualization)")

    parser.add_argument("--raw_extra", action="store_true",
                        help="Write extra bytes: x_raw/y_raw/z_raw (lossless)")
    parser.add_argument("--raw_dtype", type=str, default="float32",
                        choices=["float32", "float64"],
                        help="Data type for raw extra bytes")

    parser.add_argument("--scale_decimals", type=int, default=6,
                        help="LAS scale precision: 10^-scale_decimals (aligned with export script)")

    parser.add_argument("--out_prefix", type=str, default="predicted_final_ALIGNED",
                        help="Output LAS filename prefix")

    # ✅ New: IoU computation mode (does not affect original default behavior)
    parser.add_argument("--iou_mode", type=str, default="index",
                        choices=["index", "nn"],
                        help="IoU mode: index = same-index pointwise (default); nn = nearest neighbor alignment to original scene ground truth point set")
    parser.add_argument("--nn_use_shift_coords", action="store_true",
                        help="Only effective when iou_mode=nn: perform nearest neighbor in SHIFT coordinate system (ref also shifted accordingly)")

    args = parser.parse_args()

    export_world = bool(args.export_world)
    export_shift = bool(args.export_shift)

    if (not export_world) and (not export_shift):
        export_shift = True

    # For use in nn_align_gt_for_points (avoid changing function signature)
    globals()["args"] = args

    test(
        split=args.split,
        files=args.files,
        export_world=export_world,
        export_shift=export_shift,
        raw_extra=bool(args.raw_extra),
        raw_dtype_str=args.raw_dtype,
        out_prefix=args.out_prefix,
        scale_decimals=int(args.scale_decimals),
        iou_mode=args.iou_mode,
        nn_use_shift_coords=bool(args.nn_use_shift_coords),
    )
```