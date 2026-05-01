"""
evaluation.py — Model Evaluation & Visualization
=================================================
Generates detailed evaluation metrics and plots for all trained models.

Outputs:
  - Classification report (per-model)
  - Confusion matrix heatmaps
  - ROC curves (one-vs-rest)
  - Feature importance chart (for tree-based models)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

OUTPUT_DIR = "outputs"


def print_classification_reports(results: dict, y_test):
    """Print detailed classification report for each model."""
    print("\n" + "=" * 50)
    print("📋 CLASSIFICATION REPORTS")
    print("=" * 50)
    for name, res in results.items():
        print(f"\n--- {name} ---")
        print(classification_report(y_test, res["predictions"]))


def plot_confusion_matrices(results: dict, y_test, label_names=None):
    """Plot confusion matrix for each model in a grid."""
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(5 * n_models, 5))
    if n_models == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["predictions"])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=label_names, yticklabels=label_names,
            linewidths=0.5, linecolor="white",
        )
        acc = res["accuracy"]
        ax.set_title(f"{name}\nAcc: {acc:.3f}", fontsize=12, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    plt.suptitle("Confusion Matrices", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.savefig(f"{OUTPUT_DIR}/confusion_matrices.png",
                bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print(f"📊 Saved: {OUTPUT_DIR}/confusion_matrices.png")


def plot_roc_curves(results: dict, y_test, n_classes: int = 5):
    """Plot ROC curves (one-vs-rest) for models that support predict_proba."""
    classes = sorted(np.unique(y_test))
    y_test_bin = label_binarize(y_test, classes=classes)

    fig, ax = plt.subplots(figsize=(10, 8))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6"]

    for color, (name, res) in zip(colors, results.items()):
        if "y_proba" not in res:
            continue
        y_prob = res["y_proba"]

        # Macro-average ROC
        fpr_macro, tpr_macro = [], []
        for i in range(len(classes)):
            fpr_i, tpr_i, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
            fpr_macro.append(fpr_i)
            tpr_macro.append(tpr_i)

        # Mean ROC
        all_fpr = np.unique(np.concatenate(fpr_macro))
        mean_tpr = np.zeros_like(all_fpr)
        for i in range(len(classes)):
            mean_tpr += np.interp(all_fpr, fpr_macro[i], tpr_macro[i])
        mean_tpr /= len(classes)
        roc_auc = auc(all_fpr, mean_tpr)

        ax.plot(all_fpr, mean_tpr, color=color, lw=2,
                label=f"{name} (AUC = {roc_auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves (Macro-Averaged)", fontsize=16, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.savefig(f"{OUTPUT_DIR}/roc_curves.png",
                bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print(f"📊 Saved: {OUTPUT_DIR}/roc_curves.png")


def plot_feature_importance(model, feature_names: list, model_name: str = "Best Model"):
    """Plot feature importance for tree-based models."""
    if not hasattr(model, "feature_importances_"):
        print(f"⚠️  {model_name} doesn't support feature_importances_")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_names)))
    sorted_colors = [colors[i] for i in indices]

    bars = ax.barh(
        range(len(feature_names)),
        importances[indices],
        color=sorted_colors,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.set_yticks(range(len(feature_names)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel("Importance", fontsize=12)
    ax.set_title(f"Feature Importance — {model_name}",
                 fontsize=16, fontweight="bold")

    # Add value labels
    for bar in bars:
        width = bar.get_width()
        ax.text(width + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{width:.3f}", ha="left", va="center", fontsize=9)

    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    fig.savefig(f"{OUTPUT_DIR}/feature_importance.png",
                bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print(f"📊 Saved: {OUTPUT_DIR}/feature_importance.png")


def run_full_evaluation(results: dict, y_test, feature_names: list,
                        best_name: str, X_test=None):
    """Run all evaluations."""
    print("\n" + "=" * 50)
    print("📊 MODEL EVALUATION")
    print("=" * 50)

    # Get label names
    classes = sorted(np.unique(y_test))
    label_names = [str(c) for c in classes]

    # Classification reports
    print_classification_reports(results, y_test)

    # Confusion matrices
    plot_confusion_matrices(results, y_test, label_names)

    # Compute probabilities for ROC
    if X_test is not None:
        for name, res in results.items():
            model = res["model"]
            if hasattr(model, "predict_proba"):
                res["y_proba"] = model.predict_proba(X_test)
        plot_roc_curves(results, y_test, n_classes=len(classes))

    # Feature importance for best model
    best_model = results[best_name]["model"]
    plot_feature_importance(best_model, feature_names, best_name)

    print(f"\n✅ All evaluation outputs saved to {OUTPUT_DIR}/")


# ---- CLI Entry Point ----
if __name__ == "__main__":
    print("Run via main.py for full evaluation pipeline.")
