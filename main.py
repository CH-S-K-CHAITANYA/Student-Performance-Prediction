"""
main.py — Full Pipeline Runner
===============================
Runs the complete Student Performance Prediction pipeline:
  1. Generate synthetic data
  2. EDA & visualizations
  3. Feature engineering
  4. Preprocessing
  5. Model training & comparison
  6. Evaluation
  7. Sample prediction
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_generator import generate_student_data, save_dataset
from eda import run_full_eda
from feature_engineering import engineer_features
from preprocessing import prepare_data
from model_training import train_all_models, select_best_model, save_best_model, plot_model_comparison
from evaluation import run_full_evaluation
from predictor import StudentPredictor


def main():
    print("=" * 60)
    print("🎓 STUDENT PERFORMANCE PREDICTION SYSTEM")
    print("=" * 60)

    # Phase 1: Generate Data
    print("\n📦 PHASE 1: Generating synthetic student data...")
    df = generate_student_data(n_students=1000)
    save_dataset(df, "data/student_data.csv")

    # Phase 2: EDA
    print("\n📈 PHASE 2: Exploratory Data Analysis...")
    run_full_eda(df)

    # Phase 3: Feature Engineering
    print("\n🔬 PHASE 3: Feature Engineering...")
    df = engineer_features(df)
    save_dataset(df, "data/student_data_engineered.csv")

    # Phase 4: Preprocessing
    print("\n🔧 PHASE 4: Preprocessing...")
    data = prepare_data(df)

    # Phase 5: Model Training
    print("\n🤖 PHASE 5: Model Training...")
    results = train_all_models(
        data["X_train"], data["y_train"],
        data["X_test"], data["y_test"]
    )
    best_name, best_model = select_best_model(results)
    save_best_model(best_model, best_name)
    plot_model_comparison(results)

    # Phase 6: Evaluation
    print("\n📊 PHASE 6: Evaluation...")
    run_full_evaluation(
        results, data["y_test"], data["feature_names"],
        best_name, data["X_test"]
    )

    # Phase 7: Sample Prediction
    print("\n🎯 PHASE 7: Sample Prediction...")
    predictor = StudentPredictor()
    sample = {
        "gender": "Female", "age": 17,
        "parental_education": "Graduate",
        "study_hours_per_week": 25, "attendance_pct": 92,
        "previous_scores": 78, "failures": 0,
        "extracurricular": "Yes", "internet_access": "Yes",
        "tutoring": "Yes", "family_size": "Medium (4-5)",
        "parental_support": "High", "free_time": 2,
        "health": 5, "absences": 1, "sleep_hours": 8.0,
    }
    result = predictor.predict(sample)
    print(f"\n   Student Profile: Studious, high attendance, graduate parents")
    print(f"   Predicted Grade: {result['predicted_grade']}")
    print(f"   Confidence: {result['confidence']:.1%}")
    print(f"   Probabilities: {result['probabilities']}")

    print("\n" + "=" * 60)
    print("✅ PIPELINE COMPLETE!")
    print(f"   📂 Data:    data/")
    print(f"   📊 Charts:  outputs/")
    print(f"   🤖 Models:  models/")
    print(f"   🚀 Run dashboard: streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
