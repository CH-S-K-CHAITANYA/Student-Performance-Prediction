"""
preprocessing.py — Data Cleaning & Encoding
============================================
Handles missing values, encodes categorical variables,
scales numeric features, and splits data for training.
"""

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import joblib


def load_data(path: str = "data/student_data.csv") -> pd.DataFrame:
    """Load the student dataset from CSV."""
    df = pd.read_csv(path)
    print(f"📂 Loaded {len(df)} records from {path}")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values:
      - Numeric columns: fill with median
      - Categorical columns: fill with mode
    """
    df = df.copy()
    missing_before = df.isnull().sum().sum()

    for col in df.columns:
        if df[col].isnull().sum() > 0:
            if df[col].dtype in ["float64", "int64"]:
                df[col].fillna(df[col].median(), inplace=True)
            else:
                df[col].fillna(df[col].mode()[0], inplace=True)

    missing_after = df.isnull().sum().sum()
    print(f"🧹 Missing values: {missing_before} → {missing_after}")
    return df


def encode_categoricals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Encode all categorical columns using LabelEncoder.
    Returns the encoded DataFrame and a dict of encoders.
    """
    df = df.copy()
    encoders = {}
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    # Exclude student_id from encoding
    if "student_id" in categorical_cols:
        categorical_cols.remove("student_id")

    for col in categorical_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        print(f"   🏷️  Encoded '{col}': {list(le.classes_)}")

    print(f"✅ Encoded {len(categorical_cols)} categorical columns")
    return df, encoders


def scale_features(
    X_train: pd.DataFrame, X_test: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Scale numeric features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )
    print(f"📏 Scaled {X_train.shape[1]} features")
    return X_train_scaled, X_test_scaled, scaler


def prepare_data(
    df: pd.DataFrame,
    target_col: str = "final_grade",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Full preprocessing pipeline:
      1. Handle missing values
      2. Encode categoricals
      3. Split features / target
      4. Train-test split
      5. Scale features

    Returns a dict with all artifacts needed for training.
    """
    print("\n" + "=" * 50)
    print("🔧 PREPROCESSING PIPELINE")
    print("=" * 50)

    # Step 1: Clean
    df = handle_missing_values(df)

    # Step 2: Encode
    df_encoded, encoders = encode_categoricals(df)

    # Step 3: Separate features and target
    drop_cols = ["student_id", target_col, "final_score"]
    feature_cols = [c for c in df_encoded.columns if c not in drop_cols]

    X = df_encoded[feature_cols]
    y = df_encoded[target_col]

    print(f"\n📊 Features: {X.shape[1]} | Target: '{target_col}'")
    print(f"   Target distribution:\n{y.value_counts().sort_index().to_string()}")

    # Step 4: Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"\n✂️  Split: Train={len(X_train)}, Test={len(X_test)}")

    # Step 5: Scale
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Save artifacts
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(encoders, "models/encoders.pkl")
    print("💾 Saved scaler and encoders to models/")

    return {
        "X_train": X_train_scaled,
        "X_test": X_test_scaled,
        "y_train": y_train,
        "y_test": y_test,
        "feature_names": feature_cols,
        "encoders": encoders,
        "scaler": scaler,
        "df_clean": df,
        "df_encoded": df_encoded,
    }


# ---- CLI Entry Point ----
if __name__ == "__main__":
    df = load_data()
    result = prepare_data(df)
    print(f"\n✅ Preprocessing complete!")
    print(f"   Train shape: {result['X_train'].shape}")
    print(f"   Test shape:  {result['X_test'].shape}")
