"""
data_generator.py — Synthetic Student Data Generator
=====================================================
Generates realistic synthetic student data for the prediction system.
This simulates real-world student records that schools/colleges would have.

Features Generated:
  - Demographics: gender, age, parental education
  - Academic: study hours, attendance, previous grades
  - Behavioral: extracurricular, internet access, tutoring
  - Social: family size, parental support, free time
  - Target: final grade (A/B/C/D/F)
"""

import os
import numpy as np
import pandas as pd


def generate_student_data(n_students: int = 1000, seed: int = 42) -> pd.DataFrame:
    """
    Generate synthetic student performance data.

    Parameters
    ----------
    n_students : int
        Number of student records to generate (default: 1000).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame containing synthetic student records.
    """
    np.random.seed(seed)

    # ---- Demographics ----
    student_id = [f"STU{str(i).zfill(4)}" for i in range(1, n_students + 1)]
    gender = np.random.choice(["Male", "Female"], n_students, p=[0.52, 0.48])
    age = np.random.randint(15, 23, n_students)

    parental_education = np.random.choice(
        ["None", "Primary", "Secondary", "Higher", "Graduate"],
        n_students,
        p=[0.05, 0.15, 0.30, 0.30, 0.20],
    )

    # ---- Academic Factors ----
    # Study hours per week (0-40), influenced by parental education
    edu_bonus = {
        "None": -3, "Primary": -1, "Secondary": 0, "Higher": 2, "Graduate": 4
    }
    study_hours = np.clip(
        np.random.normal(15, 7, n_students)
        + np.array([edu_bonus[e] for e in parental_education]),
        0, 40,
    ).round(1)

    # Attendance percentage (0-100)
    attendance = np.clip(np.random.normal(75, 15, n_students), 10, 100).round(1)

    # Previous exam scores (0-100)
    previous_scores = np.clip(np.random.normal(60, 18, n_students), 0, 100).round(1)

    # Number of failures in past (0-4)
    failures = np.random.choice([0, 1, 2, 3], n_students, p=[0.60, 0.25, 0.10, 0.05])

    # ---- Behavioral Factors ----
    extracurricular = np.random.choice(["Yes", "No"], n_students, p=[0.45, 0.55])
    internet_access = np.random.choice(["Yes", "No"], n_students, p=[0.80, 0.20])
    tutoring = np.random.choice(["Yes", "No"], n_students, p=[0.30, 0.70])

    # ---- Social/Personal Factors ----
    family_size = np.random.choice(
        ["Small (≤3)", "Medium (4-5)", "Large (>5)"],
        n_students,
        p=[0.25, 0.50, 0.25],
    )
    parental_support = np.random.choice(
        ["Low", "Medium", "High"],
        n_students,
        p=[0.20, 0.45, 0.35],
    )
    free_time = np.random.randint(1, 6, n_students)           # 1-5 scale
    health = np.random.randint(1, 6, n_students)               # 1-5 scale
    absences = np.random.poisson(lam=5, size=n_students)       # count
    sleep_hours = np.clip(np.random.normal(7, 1.2, n_students), 3, 12).round(1)

    # ---- Target: Final Score (composite, realistic) ----
    # Build a weighted score influenced by all factors
    score = (
        0.25 * study_hours / 40 * 100
        + 0.20 * attendance
        + 0.20 * previous_scores
        + 0.05 * np.where(extracurricular == "Yes", 80, 40)
        + 0.05 * np.where(tutoring == "Yes", 85, 50)
        + 0.05 * np.array(
            [{"Low": 30, "Medium": 60, "High": 90}[s] for s in parental_support]
        )
        + 0.05 * health / 5 * 100
        + 0.05 * sleep_hours / 12 * 100
        - 0.05 * failures * 25
        - 0.05 * absences / 30 * 100
    )
    # Add noise
    score = np.clip(score + np.random.normal(0, 5, n_students), 0, 100).round(1)

    # Map score to grade
    def score_to_grade(s):
        if s >= 85:
            return "A"
        elif s >= 70:
            return "B"
        elif s >= 55:
            return "C"
        elif s >= 40:
            return "D"
        else:
            return "F"

    final_grade = [score_to_grade(s) for s in score]

    # ---- Assemble DataFrame ----
    df = pd.DataFrame({
        "student_id": student_id,
        "gender": gender,
        "age": age,
        "parental_education": parental_education,
        "study_hours_per_week": study_hours,
        "attendance_pct": attendance,
        "previous_scores": previous_scores,
        "failures": failures,
        "extracurricular": extracurricular,
        "internet_access": internet_access,
        "tutoring": tutoring,
        "family_size": family_size,
        "parental_support": parental_support,
        "free_time": free_time,
        "health": health,
        "absences": absences,
        "sleep_hours": sleep_hours,
        "final_score": score,
        "final_grade": final_grade,
    })

    # Inject ~3% missing values to simulate real-world data
    mask_cols = [
        "study_hours_per_week", "attendance_pct", "previous_scores",
        "sleep_hours", "free_time",
    ]
    for col in mask_cols:
        mask = np.random.random(n_students) < 0.03
        df.loc[mask, col] = np.nan

    return df


def save_dataset(df: pd.DataFrame, path: str = "data/student_data.csv") -> str:
    """Save DataFrame to CSV and return the path."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"✅ Dataset saved: {path} ({len(df)} records, {df.shape[1]} features)")
    return path


# ---- CLI Entry Point ----
if __name__ == "__main__":
    df = generate_student_data(n_students=1000)
    save_dataset(df)
    print("\nSample data:")
    print(df.head())
    print(f"\nGrade distribution:\n{df['final_grade'].value_counts().sort_index()}")
