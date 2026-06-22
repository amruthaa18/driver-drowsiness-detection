"""
Dataset Preparation Module
===========================
Supports:
  • MRL Eye Dataset  (84,898 images, IR + RGB, real drivers)
  • NTHU-DDD         (video-based, 4 drowsiness levels)
  • Custom webcam recordings
Novel augmentation pipeline with MixUp for robustness.
"""

import os, sys, random, zipfile, urllib.request
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DATA_DIR, TRAIN_CONFIG, MODEL_CONFIG


# ─────────────────────────────────────────────────────────────
#  Demo dataset generator
# ─────────────────────────────────────────────────────────────
def create_demo_dataset(n_per_class=500):
    demo_dir = os.path.join(DATA_DIR, "demo")
    for cls in ["open", "closed"]:
        os.makedirs(os.path.join(demo_dir, cls), exist_ok=True)

    print(f"[INFO] Creating demo dataset ({n_per_class} images/class)…")
    for cls_idx, cls_name in enumerate(["open", "closed"]):
        for i in range(n_per_class):
            img = np.zeros((64, 64, 3), dtype=np.uint8)
            img[:] = (180 + np.random.randint(-20, 20),
                      130 + np.random.randint(-20, 20),
                      100 + np.random.randint(-20, 20))
            if cls_name == "open":
                cv2.ellipse(img, (32, 32), (25, 14), 0, 0, 360, (240, 240, 240), -1)
                cv2.circle(img, (32, 32), 10, (60, 100, 160), -1)
                cv2.circle(img, (32, 32), 5, (10, 10, 10), -1)
            else:
                cv2.ellipse(img, (32, 32), (25, 5), 0, 0, 360, (150, 100, 80), -1)
                cv2.line(img, (7, 32), (57, 32), (80, 50, 40), 2)

            noise = np.random.randint(-15, 15, img.shape, dtype=np.int16)
            img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            path = os.path.join(demo_dir, cls_name, f"{i:05d}.png")
            cv2.imwrite(path, img)

    print("[INFO] Demo dataset created.")
    return demo_dir


# ─────────────────────────────────────────────────────────────
#  MRL Eye Dataset Loader
# ─────────────────────────────────────────────────────────────
def load_mrl_dataset(data_root, img_size=(64, 64), max_per_class=10000):
    images, labels = [], []
    counts = {0: 0, 1: 0}

    all_files = list(Path(data_root).rglob("*.png")) + \
                list(Path(data_root).rglob("*.jpg"))
    random.shuffle(all_files)

    for fpath in tqdm(all_files, desc="Loading MRL"):
        stem = fpath.stem
        parts = stem.split("_")
        if len(parts) < 7:
            continue
        try:
            state = int(parts[6])
        except ValueError:
            continue
        if counts.get(state, 0) >= max_per_class:
            continue

        img = cv2.imread(str(fpath))
        if img is None:
            continue
        img = cv2.resize(img, img_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        images.append(img)
        labels.append(state)
        counts[state] = counts.get(state, 0) + 1

    print(f"[INFO] MRL loaded  open={counts.get(1,0)}  closed={counts.get(0,0)}")
    return np.array(images, dtype=np.float32) / 255.0, np.array(labels)


def load_generic_dataset(data_root, img_size=(64, 64), class_map=None):
    if class_map is None:
        dirs = sorted([d for d in os.listdir(data_root)
                       if os.path.isdir(os.path.join(data_root, d))])
        class_map = {name: i for i, name in enumerate(dirs)}

    images, labels = [], []
    for cls_name, cls_idx in class_map.items():
        cls_dir = os.path.join(data_root, cls_name)
        if not os.path.isdir(cls_dir):
            continue
        files = [f for f in os.listdir(cls_dir)
                 if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        for fname in tqdm(files, desc=f"  {cls_name}"):
            img = cv2.imread(os.path.join(cls_dir, fname))
            if img is None:
                continue
            img = cv2.resize(img, img_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(cls_idx)

    print(f"[INFO] Loaded {len(images)} images from {data_root}")
    return np.array(images, dtype=np.float32) / 255.0, np.array(labels)


# ─────────────────────────────────────────────────────────────
#  MixUp augmentation
# ─────────────────────────────────────────────────────────────
def mixup_batch(images, labels, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    batch_size = len(images)
    idx = np.random.permutation(batch_size)
    mixed_images = lam * images + (1 - lam) * images[idx]
    mixed_labels = lam * labels + (1 - lam) * labels[idx]
    return mixed_images, mixed_labels


# ─────────────────────────────────────────────────────────────
#  tf.data augmentation (pure TF ops only — no .numpy())
# ─────────────────────────────────────────────────────────────
def augment_image(image, label):
    """On-the-fly augmentation for tf.data (pure TF ops only)."""
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, 0.2)
    image = tf.image.random_contrast(image, 0.8, 1.2)
    image = tf.image.random_saturation(image, 0.8, 1.2)
    image = tf.image.random_hue(image, 0.05)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def build_tf_dataset(images, labels, batch_size=32,
                     augment=True, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices(
        (images.astype(np.float32), labels.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(images), seed=42)
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds


# ─────────────────────────────────────────────────────────────
#  Class weight computation
# ─────────────────────────────────────────────────────────────
def get_class_weights(labels):
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=labels)
    return dict(zip(classes.astype(int), weights))


# ─────────────────────────────────────────────────────────────
#  Master data loader
# ─────────────────────────────────────────────────────────────
def prepare_data(dataset_path=None, use_demo=False,
                 img_size=(64, 64), test_size=0.15, val_size=0.15):
    if use_demo or dataset_path is None:
        root = create_demo_dataset()
        X, y = load_generic_dataset(root, img_size,
                                    class_map={"open": 1, "closed": 0})
    else:
        sample_files = list(Path(dataset_path).rglob("*.png"))[:5]
        is_mrl = all("_" in f.stem and len(f.stem.split("_")) >= 7
                     for f in sample_files)
        if is_mrl:
            X, y = load_mrl_dataset(dataset_path, img_size)
        else:
            X, y = load_generic_dataset(dataset_path, img_size)

    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=test_size + val_size,
        stratify=y, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp,
        test_size=test_size / (test_size + val_size),
        stratify=y_tmp, random_state=42)

    class_weights = get_class_weights(y_tr)

    print(f"\n[DATA] Train: {len(X_tr)}  Val: {len(X_val)}  Test: {len(X_test)}")
    print(f"[DATA] Class weights: {class_weights}")
    return X_tr, X_val, X_test, y_tr, y_val, y_test, class_weights


if __name__ == "__main__":
    X_tr, X_val, X_test, y_tr, y_val, y_test, cw = prepare_data(use_demo=True)
    print("Data preparation successful.")