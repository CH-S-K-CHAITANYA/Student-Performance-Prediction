"""
feature_engineering.py — Derived Feature Creation
==================================================
Creates new features from existing ones to improve model performance.
"""

import pandas as pd
import numpy as np


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features from the raw student data.

    New Features:
      - study_intensity: study_hours / (free_time + 1)
      - engagement_score: composite of extracurricular + tutoring + internet
      - academic_risk: high failures + low attendance flag
      - study_attendance_ratio: study_hours / (attendance + 1)
      - health_sleep_index: health * sleep_hours
      - is_high_absence: binary flag for absences > 10
    """
    df = df.copy()

    # 1. Study Intensity — how focused a student is relative to free time
    if "study_hours_per_week" in df.columns and "free_time" in df.columns:
        df["study_intensity"] = (
            df["study_hours_per_week"] / (df["free_time"] + 1)
        ).round(2)

    # 2. Engagement Score — composite behavioral metric
    engagement = pd.Series(0, index=df.index, dtype=float)
    if "extracurricular" in df.columns:
        val = df["extracurricular"]
        engagement += val.apply(lambda x: 1 if x == "Yes" or x == 1 else 0)
    if "tutoring" in df.columns:
        val = df["tutoring"]
        engagement += val.apply(lambda x: 1 if x == "Yes" or x == 1 else 0)
    if "internet_access" in df.columns:
        val = df["internet_access"]
        engagement += val.apply(lambda x: 1 if x == "Yes" or x == 1 else 0)
    df["engagement_score"] = engagement

    # 3. Academic Risk Flag — students with failures AND low attendance
    if "failures" in df.columns and "attendance_pct" in df.columns:
        df["academic_risk"] = (
            (df["failures"] >= 2) & (df["attendance_pct"] < 60)
        ).astype(int)
    elif "failures" in df.columns:
        df["academic_risk"] = (df["failures"] >= 2).astype(int)

    # 4. Study-Attendance Ratio
    if "study_hours_per_week" in df.columns and "attendance_pct" in df.columns:
        df["study_attendance_ratio"] = (
            df["study_hours_per_week"] / (df["attendance_pct"] / 100 + 0.01)
        ).round(2)

    # 5. Health-Sleep Index
    if "health" in df.columns and "sleep_hours" in df.columns:
        df["health_sleep_index"] = (df["health"] * df["sleep_hours"]).round(2)

    # 6. High Absence Flag
    if "absences" in df.columns:
        df["is_high_absence"] = (df["absences"] > 10).astype(int)

    new_cols = [
        c for c in df.columns
        if c in [
            "study_intensity", "engagement_score", "academic_risk",
            "study_attendance_ratio", "health_sleep_index", "is_high_absence",
        ]
    ]
    print(f"🔬 Engineered {len(new_cols)} new features: {new_cols}")

    return df


# ---- CLI Entry Point ----
if __name__ == "__main__":
    df = pd.read_csv("data/student_data.csv")
    df = engineer_features(df)
    print(df[["student_id", "study_intensity", "engagement_score",
              "academic_risk", "health_sleep_index"]].head(10))
