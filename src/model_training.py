"""
model_training.py — Multi-Model Training & Comparison
=====================================================
Trains 4 classification models, compares them, and saves the best one.

Models:
  1. Logistic Regression
  2. Random Forest Classifier
  3. Support Vector Machine (SVM)
  4. XGBoost Classifier
"""

import os
import time
import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score


def get_models() -> dict:
    """Return a dictionary of model instances to train."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42, multi_class="multinomial"
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
        ),
        "SVM": SVC(
            kernel="rbf", C=1.0, gamma="scale", random_state=42, probability=True
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric="mlogloss",
        ),
    }


def train_all_models(X_train, y_train, X_test, y_test) -> dict:
    """
    Train all models and return results dict.

    Returns
    -------
    dict with keys: model_name -> {model, accuracy, f1, train_time}
    """
    print("\n" + "=" * 50)
    print("🤖 MODEL TRAINING")
    print("=" * 50)

    models = get_models()
    results = {}

    for name, model in models.items():
        print(f"\n🔄 Training: {name}...")
        start = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - start

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        results[name] = {
            "model": model,
            "accuracy": acc,
            "f1_score": f1,
            "train_time": round(train_time, 2),
            "predictions": y_pred,
        }
        print(f"   ✅ Accuracy: {acc:.4f} | F1: {f1:.4f} | Time: {train_time:.2f}s")

    return results


def select_best_model(results: dict) -> tuple[str, object]:
    """Select the model with the highest F1 score."""
    best_name = max(results, key=lambda k: results[k]["f1_score"])
    best_model = results[best_name]["model"]
    print(f"\n🏆 Best Model: {best_name}")
    print(f"   Accuracy: {results[best_name]['accuracy']:.4f}")
    print(f"   F1 Score: {results[best_name]['f1_score']:.4f}")
    return best_name, best_model


def save_best_model(model, name: str, path: str = "models/best_model.pkl"):
    """Save the best model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"💾 Saved '{name}' to {path}")


def plot_model_comparison(results: dict):
    """Bar chart comparing model performance."""
    names = list(results.keys())
    accuracies = [results[n]["accuracy"] for n in names]
    f1_scores = [results[n]["f1_score"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(names))
    width = 0.35

    bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy",
                   color="#3498db", edgecolor="white", linewidth=1.5)
    bars2 = ax.bar(x + width / 2, f1_scores, width, label="F1 Score",
                   color="#2ecc71", edgecolor="white", linewidth=1.5)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", fontsize=9, fontweight="bold")
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{bar.get_height():.3f}", ha="center", fontsize=9, fontweight="bold")

    ax.set_title("Model Performance Comparison", fontsize=16, fontweight="bold")
    ax.set_xlabel("Model")
    ax.set_ylabel("Score")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis="y", alpha=0.3)

    os.makedirs("outputs", exist_ok=True)
    fig.savefig("outputs/model_comparison.png", bbox_inches="tight", facecolor="white", dpi=150)
    plt.close(fig)
    print("📊 Saved: outputs/model_comparison.png")


# ---- CLI Entry Point ----
if __name__ == "__main__":
    from preprocessing import load_data, prepare_data
    from feature_engineering import engineer_features

    df = load_data()
    df = engineer_features(df)
    data = prepare_data(df)

    results = train_all_models(
        data["X_train"], data["y_train"], data["X_test"], data["y_test"]
    )
    best_name, best_model = select_best_model(results)
    save_best_model(best_model, best_name)
    plot_model_comparison(results)
