"""
Training Script – MMABA Driver Drowsiness Detection
"""

import os, sys, json, time
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import backend as K
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import MODEL_DIR, LOG_DIR, TRAIN_CONFIG, MODEL_CONFIG
from src.dataset import prepare_data, build_tf_dataset, mixup_batch
from src.model import build_lightweight_model

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
#  Cosine-restart LR schedule
# ─────────────────────────────────────────────────────────────
class CosineRestartSchedule(keras.callbacks.Callback):
    def __init__(self, base_lr=1e-3, min_lr=1e-6,
                 cycle_epochs=20, warmup=5):
        super().__init__()
        self.base_lr = base_lr
        self.min_lr  = min_lr
        self.cycle_epochs = cycle_epochs
        self.warmup  = warmup

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup:
            lr = self.base_lr * (epoch + 1) / self.warmup
        else:
            progress = ((epoch - self.warmup) % self.cycle_epochs) / self.cycle_epochs
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1 + np.cos(np.pi * progress))
        self.model.optimizer.learning_rate.assign(lr)
        print(f"\n[LR] epoch {epoch+1} → {lr:.2e}")


# ─────────────────────────────────────────────────────────────
#  Callbacks
# ─────────────────────────────────────────────────────────────
def get_callbacks(model_name="lightweight_ddd"):
    ckpt_path = os.path.join(MODEL_DIR, f"{model_name}_best.h5")
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            ckpt_path, monitor="val_auc",
            save_best_only=True, mode="max", verbose=1),
        keras.callbacks.EarlyStopping(
            monitor="val_auc", patience=12,
            mode="max", restore_best_weights=True, verbose=1),
        keras.callbacks.CSVLogger(
            os.path.join(LOG_DIR, f"{model_name}_training.csv")),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=5,
            min_lr=1e-7, verbose=1),
        CosineRestartSchedule(
            base_lr=TRAIN_CONFIG["learning_rate"],
            warmup=TRAIN_CONFIG["warmup_epochs"]),
    ]
    return callbacks, ckpt_path


# ─────────────────────────────────────────────────────────────
#  Plot training history
# ─────────────────────────────────────────────────────────────
def plot_history(history, save_dir=LOG_DIR):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("MMABA Training History", fontsize=14, fontweight="bold")

    pairs = [("accuracy", "Accuracy"), ("loss", "Loss"), ("auc", "AUC-ROC")]
    for ax, (key, title) in zip(axes, pairs):
        if key in history:
            ax.plot(history[key], label="Train", linewidth=2)
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label="Val",
                    linewidth=2, linestyle="--")
        ax.set_title(title)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("Epoch")

    plt.tight_layout()
    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"[INFO] History plot saved → {path}")


# ─────────────────────────────────────────────────────────────
#  Main training routine
# ─────────────────────────────────────────────────────────────
def train_lightweight(dataset_path=None, use_demo=False,
                      epochs=None, model_name="lightweight_ddd"):
    cfg = TRAIN_CONFIG
    if epochs is None:
        epochs = cfg["epochs"]

    # Data
    X_tr, X_val, X_test, y_tr, y_val, y_test, cw = prepare_data(
        dataset_path, use_demo, img_size=(64, 64))

    # Convert labels to one-hot (2 classes)
    from tensorflow.keras.utils import to_categorical
    y_tr_oh   = to_categorical(y_tr,   num_classes=2)
    y_val_oh  = to_categorical(y_val,  num_classes=2)
    y_test_oh = to_categorical(y_test, num_classes=2)

    # MixUp on training data
    X_tr_mx, y_tr_mx = mixup_batch(X_tr, y_tr_oh.astype(np.float32), alpha=0.4)
    X_train_final = np.concatenate([X_tr, X_tr_mx], axis=0)
    y_train_final = np.concatenate([y_tr_oh, y_tr_mx], axis=0)

    train_ds = build_tf_dataset(X_train_final, y_train_final,
                                cfg["batch_size"], augment=True)
    val_ds   = build_tf_dataset(X_val, y_val_oh,
                                cfg["batch_size"], augment=False, shuffle=False)

    # Model
    model = build_lightweight_model(input_shape=(64, 64, 3))

    optimizer = keras.optimizers.Adam(learning_rate=cfg["learning_rate"])

    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    model.summary()

    callbacks, ckpt_path = get_callbacks(model_name)

    print(f"\n[TRAIN] Starting training for {epochs} epochs …")
    t0 = time.time()
    hist = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=cw,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.time() - t0
    print(f"[TRAIN] Finished in {elapsed/60:.1f} min")

    # Evaluate on test set
    print("\n[EVAL] Test set evaluation …")
    if os.path.exists(ckpt_path):
        model.load_weights(ckpt_path)
    test_ds = build_tf_dataset(X_test, y_test_oh, cfg["batch_size"],
                               augment=False, shuffle=False)
    results = model.evaluate(test_ds, verbose=1)
    metrics_dict = dict(zip(model.metrics_names, results))
    print(f"[EVAL] Results: {metrics_dict}")

    # Save full model
    final_path = os.path.join(MODEL_DIR, f"{model_name}_final.h5")
    model.save(final_path)
    print(f"[INFO] Model saved → {final_path}")

    # Save metrics JSON
    with open(os.path.join(LOG_DIR, f"{model_name}_metrics.json"), "w") as f:
        json.dump({**metrics_dict, "training_time_min": elapsed/60}, f, indent=2)

    plot_history(hist.history)

    # TFLite export
    export_tflite(model, model_name)

    return model, hist, metrics_dict


# ─────────────────────────────────────────────────────────────
#  TFLite export
# ─────────────────────────────────────────────────────────────
def export_tflite(model, model_name, quantize=True):
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        if quantize:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()
        path = os.path.join(MODEL_DIR, f"{model_name}.tflite")
        with open(path, "wb") as f:
            f.write(tflite_model)
        print(f"[INFO] TFLite model saved → {path}  "
              f"({os.path.getsize(path)/1e6:.1f} MB)")
    except Exception as e:
        print(f"[WARN] TFLite export failed: {e}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--demo",    action="store_true")
    parser.add_argument("--epochs",  type=int, default=15)
    args = parser.parse_args()

    model, hist, metrics = train_lightweight(
        dataset_path=args.dataset,
        use_demo=args.demo or (args.dataset is None),
        epochs=args.epochs,
    )
    print("\n[DONE] Training complete.")
    print(f"  Test Accuracy : {metrics.get('accuracy', 0)*100:.2f}%")
    print(f"  Test AUC      : {metrics.get('auc', 0)*100:.2f}%")