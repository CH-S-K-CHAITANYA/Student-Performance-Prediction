"""
predictor.py — Single Student Prediction
"""
import pandas as pd
import numpy as np
import joblib


class StudentPredictor:
    def __init__(self, model_path="models/best_model.pkl",
                 scaler_path="models/scaler.pkl",
                 encoders_path="models/encoders.pkl"):
        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)
        self.encoders = joblib.load(encoders_path)
        if "final_grade" in self.encoders:
            self.grade_labels = list(self.encoders["final_grade"].classes_)
        else:
            self.grade_labels = ["A", "B", "C", "D", "F"]

    def _engineer_single(self, df):
        df = df.copy()
        if "study_hours_per_week" in df.columns and "free_time" in df.columns:
            df["study_intensity"] = (df["study_hours_per_week"] / (df["free_time"] + 1)).round(2)
        engagement = 0
        for col in ["extracurricular", "tutoring", "internet_access"]:
            if col in df.columns:
                engagement += (df[col] == 1).astype(int)
        df["engagement_score"] = engagement
        if "failures" in df.columns and "attendance_pct" in df.columns:
            df["academic_risk"] = ((df["failures"] >= 2) & (df["attendance_pct"] < 60)).astype(int)
        elif "failures" in df.columns:
            df["academic_risk"] = (df["failures"] >= 2).astype(int)
        if "study_hours_per_week" in df.columns and "attendance_pct" in df.columns:
            df["study_attendance_ratio"] = (df["study_hours_per_week"] / (df["attendance_pct"] / 100 + 0.01)).round(2)
        if "health" in df.columns and "sleep_hours" in df.columns:
            df["health_sleep_index"] = (df["health"] * df["sleep_hours"]).round(2)
        if "absences" in df.columns:
            df["is_high_absence"] = (df["absences"] > 10).astype(int)
        return df

    def predict(self, student_data: dict) -> dict:
        df = pd.DataFrame([student_data])
        for col, le in self.encoders.items():
            if col in df.columns and col != "final_grade":
                try:
                    df[col] = le.transform(df[col].astype(str))
                except ValueError:
                    df[col] = 0
        df = self._engineer_single(df)
        expected = self.scaler.feature_names_in_
        for feat in expected:
            if feat not in df.columns:
                df[feat] = 0
        df = df[expected]
        df_scaled = pd.DataFrame(self.scaler.transform(df), columns=expected)
        pred_encoded = self.model.predict(df_scaled)[0]
        probas = {}
        confidence = 0.0
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(df_scaled)[0]
            for i, grade in enumerate(self.grade_labels):
                probas[grade] = round(float(proba[i]), 4)
            confidence = float(max(proba))
        if "final_grade" in self.encoders:
            predicted_grade = self.encoders["final_grade"].inverse_transform([pred_encoded])[0]
        else:
            predicted_grade = str(pred_encoded)
        return {"predicted_grade": predicted_grade, "confidence": round(confidence, 4), "probabilities": probas}


if __name__ == "__main__":
    predictor = StudentPredictor()
    sample = {"gender": "Male", "age": 18, "parental_education": "Higher",
              "study_hours_per_week": 20, "attendance_pct": 85, "previous_scores": 72,
              "failures": 0, "extracurricular": "Yes", "internet_access": "Yes",
              "tutoring": "No", "family_size": "Medium (4-5)", "parental_support": "High",
              "free_time": 3, "health": 4, "absences": 2, "sleep_hours": 7.5}
    result = predictor.predict(sample)
    print(f"Prediction: {result['predicted_grade']}, Confidence: {result['confidence']:.1%}")
