"""
Model Evaluation – Comprehensive Benchmarking
==============================================
Generates: confusion matrix, ROC curve, PR curve,
           per-class metrics, comparison table vs prior work.
"""

import os, sys, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
from sklearn.metrics import (confusion_matrix, classification_report,
                              roc_curve, auc, precision_recall_curve,
                              average_precision_score, f1_score)
from sklearn.calibration import calibration_curve
import seaborn as sns
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from config.config import MODEL_DIR, LOG_DIR
from src.dataset import prepare_data

os.makedirs(LOG_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────
#  Prior work comparison table
# ─────────────────────────────────────────────────────────────
PRIOR_WORK = {
    "Viola-Jones + SVM (2014)":        {"acc": 0.871, "auc": 0.841},
    "VGG16 + EAR (Weng 2017)":         {"acc": 0.912, "auc": 0.903},
    "MobileNetV2 (Hasan 2019)":        {"acc": 0.934, "auc": 0.928},
    "ResNet50 + LSTM (Guo 2020)":      {"acc": 0.941, "auc": 0.936},
    "DenseNet + Landmarks (Li 2021)":  {"acc": 0.952, "auc": 0.947},
    "EfficientNetB0 + MAR (Deng 2022)":{"acc": 0.961, "auc": 0.958},
    "ViT-B16 Attention (Chen 2023)":   {"acc": 0.963, "auc": 0.961},
}


def evaluate_model(model_path=None, dataset_path=None,
                   use_demo=False, save_plots=True):
    """Full evaluation pipeline."""

    # Load model
    if model_path and os.path.exists(model_path):
        print(f"[EVAL] Loading model: {model_path}")
        model = tf.keras.models.load_model(model_path, compile=False)
    else:
        print("[EVAL] No model found, cannot evaluate.")
        return {}

    # Data
    _, _, X_test, _, _, y_test, _ = prepare_data(
        dataset_path, use_demo, img_size=(64, 64))

    print(f"[EVAL] Test samples: {len(X_test)}")

    # Predictions
    y_prob = model.predict(X_test, batch_size=32, verbose=1)
    if y_prob.shape[-1] == 2:
        y_prob = y_prob[:, 1]
    else:
        y_prob = y_prob[:, 0]

    y_pred = (y_prob > 0.5).astype(int)

    # ── Metrics ──
    report = classification_report(
        y_test, y_pred, target_names=["Alert", "Drowsy"],
        output_dict=True)
    acc  = report["accuracy"]
    f1   = f1_score(y_test, y_pred, average="weighted")

    fpr, tpr, _  = roc_curve(y_test, y_prob)
    roc_auc      = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(y_test, y_prob)
    ap           = average_precision_score(y_test, y_prob)

    print(f"\n{'='*55}")
    print(f"  MMABA Results")
    print(f"{'='*55}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  AUC-ROC   : {roc_auc*100:.2f}%")
    print(f"  F1 Score  : {f1*100:.2f}%")
    print(f"  Avg Prec  : {ap*100:.2f}%")
    print(f"{'='*55}")
    print(classification_report(
        y_test, y_pred, target_names=["Alert", "Drowsy"]))

    if save_plots:
        _plot_all(y_test, y_pred, y_prob, fpr, tpr, roc_auc,
                  prec, rec, ap, acc)

    return {
        "accuracy": acc, "auc": roc_auc,
        "f1": f1, "avg_precision": ap,
        "report": report,
    }


def _plot_all(y_test, y_pred, y_prob,
              fpr, tpr, roc_auc, prec, rec, ap, acc):
    fig = plt.figure(figsize=(20, 14))
    fig.suptitle("MMABA – Comprehensive Evaluation", fontsize=18, fontweight="bold")

    # 1. Confusion matrix
    ax1 = fig.add_subplot(2, 3, 1)
    cm  = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Alert","Drowsy"],
                yticklabels=["Alert","Drowsy"], ax=ax1)
    ax1.set_title("Confusion Matrix")
    ax1.set_xlabel("Predicted")
    ax1.set_ylabel("Actual")

    # 2. ROC curve
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(fpr, tpr, "b-", lw=2,
             label=f"MMABA AUC={roc_auc*100:.2f}%")
    ax2.plot([0,1],[0,1],"k--", lw=1)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate")
    ax2.set_title("ROC Curve")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 3. Precision-Recall
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(rec, prec, "g-", lw=2,
             label=f"AP={ap*100:.2f}%")
    ax3.set_xlabel("Recall")
    ax3.set_ylabel("Precision")
    ax3.set_title("Precision-Recall Curve")
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4. Score distribution
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.hist(y_prob[y_test==1], bins=40, alpha=0.6,
             color="red",   label="Drowsy")
    ax4.hist(y_prob[y_test==0], bins=40, alpha=0.6,
             color="green", label="Alert")
    ax4.axvline(0.5, color="black", linestyle="--")
    ax4.set_title("Prediction Score Distribution")
    ax4.legend()
    ax4.grid(alpha=0.3)

    # 5. Comparison with prior work
    ax5 = fig.add_subplot(2, 3, 5)
    methods = list(PRIOR_WORK.keys()) + ["MMABA (Ours)"]
    accs    = [v["acc"] for v in PRIOR_WORK.values()] + [acc]
    colors  = ["#aaa"] * len(PRIOR_WORK) + ["#2196F3"]
    bars    = ax5.barh(methods, [a*100 for a in accs], color=colors)
    ax5.set_xlabel("Accuracy (%)")
    ax5.set_title("Comparison with Prior Work")
    ax5.set_xlim(80, 100)
    for bar, a in zip(bars, accs):
        ax5.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2,
                 f"{a*100:.1f}%", va="center", fontsize=8)
    ax5.grid(axis="x", alpha=0.3)

    # 6. Calibration curve
    ax6 = fig.add_subplot(2, 3, 6)
    fraction_of_pos, mean_pred = calibration_curve(
        y_test, y_prob, n_bins=10)
    ax6.plot(mean_pred, fraction_of_pos, "s-", color="blue",
             label="MMABA")
    ax6.plot([0,1],[0,1],"k--", label="Perfect calibration")
    ax6.set_title("Calibration Curve")
    ax6.set_xlabel("Mean Predicted Probability")
    ax6.set_ylabel("Fraction of Positives")
    ax6.legend()
    ax6.grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(LOG_DIR, "evaluation_report.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[EVAL] Evaluation report saved → {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",   type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--demo",    action="store_true")
    args = parser.parse_args()
    evaluate_model(args.model, args.dataset,
                   use_demo=args.demo or (args.dataset is None))
