"""
eda.py — Exploratory Data Analysis & Visualization
===================================================
Generates all charts and saves them to the outputs/ directory.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

# Consistent style
sns.set_theme(style="whitegrid", palette="viridis")
plt.rcParams.update({
    "figure.figsize": (10, 6),
    "figure.dpi": 150,
    "font.size": 11,
})

OUTPUT_DIR = "outputs"


def _save(fig, name: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"   📊 Saved: {path}")


def plot_grade_distribution(df: pd.DataFrame):
    """Bar chart of final grade distribution."""
    fig, ax = plt.subplots()
    order = ["A", "B", "C", "D", "F"]
    colors = ["#2ecc71", "#3498db", "#f1c40f", "#e67e22", "#e74c3c"]
    counts = df["final_grade"].value_counts().reindex(order, fill_value=0)
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                str(val), ha="center", fontweight="bold")
    ax.set_title("Grade Distribution", fontsize=16, fontweight="bold")
    ax.set_xlabel("Grade")
    ax.set_ylabel("Count")
    _save(fig, "grade_distribution.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    """Heatmap of feature correlations."""
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlGn",
        center=0, square=True, linewidths=0.5, ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    _save(fig, "correlation_heatmap.png")


def plot_study_vs_score(df: pd.DataFrame):
    """Scatter plot of study hours vs final score."""
    fig, ax = plt.subplots()
    scatter = ax.scatter(
        df["study_hours_per_week"], df["final_score"],
        c=df["attendance_pct"], cmap="coolwarm", alpha=0.6, edgecolors="w", s=40,
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Attendance %")
    ax.set_xlabel("Study Hours per Week")
    ax.set_ylabel("Final Score")
    ax.set_title("Study Hours vs Final Score (colored by Attendance)",
                 fontsize=14, fontweight="bold")
    _save(fig, "study_vs_score.png")


def plot_attendance_by_grade(df: pd.DataFrame):
    """Box plot of attendance by grade."""
    fig, ax = plt.subplots()
    order = ["A", "B", "C", "D", "F"]
    sns.boxplot(data=df, x="final_grade", y="attendance_pct",
                order=order, palette="Set2", ax=ax)
    ax.set_title("Attendance Distribution by Grade", fontsize=14, fontweight="bold")
    ax.set_xlabel("Final Grade")
    ax.set_ylabel("Attendance %")
    _save(fig, "attendance_by_grade.png")


def plot_feature_distributions(df: pd.DataFrame):
    """Histograms for key numeric features."""
    features = ["study_hours_per_week", "attendance_pct", "previous_scores",
                "sleep_hours", "absences", "final_score"]
    features = [f for f in features if f in df.columns]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    axes = axes.flatten()
    for i, feat in enumerate(features):
        ax = axes[i]
        ax.hist(df[feat].dropna(), bins=25, color="#3498db", edgecolor="white", alpha=0.85)
        ax.set_title(feat.replace("_", " ").title(), fontweight="bold")
        ax.set_ylabel("Count")
    plt.suptitle("Feature Distributions", fontsize=18, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, "feature_distributions.png")


def plot_parental_education_impact(df: pd.DataFrame):
    """Average score by parental education level."""
    fig, ax = plt.subplots()
    order = ["None", "Primary", "Secondary", "Higher", "Graduate"]
    means = df.groupby("parental_education")["final_score"].mean().reindex(order)
    colors = sns.color_palette("Blues_d", len(order))
    bars = ax.bar(means.index, means.values, color=colors, edgecolor="white", linewidth=1.5)
    for bar, val in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:.1f}", ha="center", fontweight="bold")
    ax.set_title("Average Score by Parental Education", fontsize=14, fontweight="bold")
    ax.set_xlabel("Parental Education Level")
    ax.set_ylabel("Average Final Score")
    _save(fig, "parental_education_impact.png")


def plot_gender_comparison(df: pd.DataFrame):
    """Grade distribution split by gender."""
    fig, ax = plt.subplots()
    order = ["A", "B", "C", "D", "F"]
    ct = pd.crosstab(df["final_grade"], df["gender"]).reindex(order)
    ct.plot(kind="bar", ax=ax, color=["#3498db", "#e74c3c"],
            edgecolor="white", linewidth=1.5)
    ax.set_title("Grade Distribution by Gender", fontsize=14, fontweight="bold")
    ax.set_xlabel("Grade")
    ax.set_ylabel("Count")
    ax.legend(title="Gender")
    ax.set_xticklabels(order, rotation=0)
    _save(fig, "gender_comparison.png")


def run_full_eda(df: pd.DataFrame):
    """Run all EDA visualizations."""
    print("\n" + "=" * 50)
    print("📈 EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    print("\n📋 Dataset Overview:")
    print(f"   Shape: {df.shape}")
    print(f"   Missing: {df.isnull().sum().sum()}")
    print(f"   Numeric cols: {len(df.select_dtypes(include=[np.number]).columns)}")
    print(f"   Categorical cols: {len(df.select_dtypes(include=['object']).columns)}")

    print(f"\n📊 Descriptive Statistics:")
    print(df.describe().round(2).to_string())

    print(f"\n🎨 Generating visualizations...")
    plot_grade_distribution(df)
    plot_correlation_heatmap(df)
    plot_study_vs_score(df)
    plot_attendance_by_grade(df)
    plot_feature_distributions(df)
    plot_parental_education_impact(df)
    plot_gender_comparison(df)
    print(f"\n✅ All EDA charts saved to {OUTPUT_DIR}/")


# ---- CLI Entry Point ----
if __name__ == "__main__":
    df = pd.read_csv("data/student_data.csv")
    run_full_eda(df)
