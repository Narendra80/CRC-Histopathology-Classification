import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

import config
from utils import plot_confusion_matrix


def compute_metrics(y9_true: np.ndarray, probs9: np.ndarray, probs2: np.ndarray = None) -> dict:
    y9_pred = np.argmax(probs9, axis=1)
    y2_true = (y9_true == config.TUM_IDX).astype(int)

    if probs2 is None:
        p_tum = probs9[:, config.TUM_IDX]
        y2_pred = (y9_pred == config.TUM_IDX).astype(int)
    else:
        p_tum = probs2[:, 1]
        y2_pred = np.argmax(probs2, axis=1)

    return {
        "9c_Acc (%)": accuracy_score(y9_true, y9_pred) * 100,
        "9c_MacroPrec (%)": precision_score(y9_true, y9_pred, average="macro", zero_division=0) * 100,
        "9c_MacroRec (%)": recall_score(y9_true, y9_pred, average="macro", zero_division=0) * 100,
        "9c_MacroF1 (%)": f1_score(y9_true, y9_pred, average="macro", zero_division=0) * 100,
        "9c_WeightedF1 (%)": f1_score(y9_true, y9_pred, average="weighted", zero_division=0) * 100,
        "9c_MacroAUC (%)": roc_auc_score(y9_true, probs9, multi_class="ovr", average="macro") * 100,
        "Bin_Acc (%)": accuracy_score(y2_true, y2_pred) * 100,
        "Bin_MacroPrec (%)": precision_score(y2_true, y2_pred, average="macro", zero_division=0) * 100,
        "Bin_MacroRec (%)": recall_score(y2_true, y2_pred, average="macro", zero_division=0) * 100,
        "Bin_TUM_Prec (%)": precision_score(y2_true, y2_pred, pos_label=1, zero_division=0) * 100,
        "Bin_TUM_Rec (%)": recall_score(y2_true, y2_pred, pos_label=1, zero_division=0) * 100,
        "Bin_MacroF1 (%)": f1_score(y2_true, y2_pred, average="macro", zero_division=0) * 100,
        "Bin_WeightedF1 (%)": f1_score(y2_true, y2_pred, average="weighted", zero_division=0) * 100,
        "Bin_AUC (%)": roc_auc_score(y2_true, p_tum) * 100,
    }


def plot_roc_curves(y9_true: np.ndarray, probs9: np.ndarray, probs2: np.ndarray, save_dir: Path) -> None:
    y_bin = label_binarize(y9_true, classes=list(range(len(config.CLASSES))))
    plt.figure(figsize=(10, 8))
    for i, cls in enumerate(config.CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs9[:, i])
        plt.plot(fpr, tpr, label=f"{cls} (AUC = {auc(fpr, tpr):.4f})")
    fpr_m, tpr_m, _ = roc_curve(y_bin.ravel(), probs9.ravel())
    plt.plot(fpr_m, tpr_m, linestyle=":", linewidth=3, label=f"Micro-average (AUC = {auc(fpr_m, tpr_m):.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Nine-Class ROC Curves (One-vs-Rest)")
    plt.legend(loc="lower right", fontsize=9)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "nine_class_roc_curve.png", dpi=300)
    plt.close()

    y2_true = (y9_true == config.TUM_IDX).astype(int)
    fpr_b, tpr_b, _ = roc_curve(y2_true, probs2[:, 1])
    plt.figure(figsize=(8, 6))
    plt.plot(fpr_b, tpr_b, linewidth=2, label=f"Binary ROC (AUC = {auc(fpr_b, tpr_b):.4f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Binary ROC Curve (Tumor vs Non-Tumor)")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / "binary_roc_curve.png", dpi=300)
    plt.close()


def evaluate_model(model, X_test: np.ndarray, y_test: np.ndarray, figure_dir: Path, out_json: Path) -> dict:
    model.eval()
    device = config.DEVICE
    X_img = torch.tensor(X_test[:, :config.VISUAL_DIM], dtype=torch.float32, device=device)
    X_sim = torch.tensor(X_test[:, config.VISUAL_DIM:], dtype=torch.float32, device=device)

    with torch.no_grad():
        o9, o2 = model(X_img, X_sim)
        probs9 = torch.softmax(o9, dim=1).cpu().numpy()
        probs2 = torch.softmax(o2, dim=1).cpu().numpy()

    metrics = compute_metrics(y_test, probs9, probs2)
    y9_pred = np.argmax(probs9, axis=1)
    y2_true = (y_test == config.TUM_IDX).astype(int)
    y2_pred = np.argmax(probs2, axis=1)

    print("\nNINE-CLASS CLASSIFICATION REPORT")
    print(classification_report(y_test, y9_pred, target_names=config.CLASSES, zero_division=0))
    print("\nBINARY CLASSIFICATION REPORT")
    print(classification_report(y2_true, y2_pred, target_names=["Non-Tumor", "Tumor"], zero_division=0))

    plot_confusion_matrix(
        confusion_matrix(y_test, y9_pred, labels=list(range(len(config.CLASSES)))),
        config.CLASSES,
        "UniMed-CLIP Multimodal - Nine-Class Confusion Matrix",
        figure_dir / "nine_class_confusion_matrix.png",
    )
    plot_confusion_matrix(
        confusion_matrix(y2_true, y2_pred, labels=[0, 1]),
        ["Non-Tumor", "Tumor"],
        "UniMed-CLIP Multimodal - Binary Confusion Matrix",
        figure_dir / "binary_confusion_matrix.png",
    )
    plot_roc_curves(y_test, probs9, probs2, figure_dir)

    with open(out_json, "w") as f:
        json.dump(metrics, f, indent=4)

    return metrics
