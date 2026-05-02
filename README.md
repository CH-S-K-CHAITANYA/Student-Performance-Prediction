# 🎓 Student Performance Prediction System

> **ML-powered system to predict student academic performance using study habits, attendance, and personal factors.**

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.1-006400)](https://xgboost.readthedocs.io)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.37-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)

---

## 📖 Overview

Student Performance Prediction is a **supervised machine learning** project that analyzes student data (study hours, attendance, past grades, parental education, etc.) to predict their final academic grade (A/B/C/D/F).

### Why It Matters

| Use Case | Description |
|---|---|
| 🚨 **Early Warning** | Identify at-risk students before they fail |
| 📊 **Data-Driven Decisions** | Help teachers allocate resources effectively |
| 🎯 **Personalized Learning** | Tailor interventions based on student profiles |
| 🛡️ **Dropout Prevention** | Detect students likely to drop out |

### Workflow

```
Student Data → Preprocessing → Feature Engineering → Model Training → Prediction → Dashboard
```

---

## 🏗️ Architecture

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│  Synthetic    │───▶│  Preprocess  │───▶│  Train 4     │───▶│  Evaluate    │
│  Data (1000)  │    │  Clean/Scale │    │  ML Models   │    │  Compare     │
└──────────────┘    └──────────────┘    └──────────────┘    └──────┬───────┘
                                                                   │
                                                                   ▼
                    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
                    │  Streamlit   │◀───│  Predict     │◀───│  Best Model  │
                    │  Dashboard   │    │  New Student  │    │  Selected    │
                    └──────────────┘    └──────────────┘    └──────────────┘
```

**Models Trained:**
- Logistic Regression
- Random Forest Classifier
- Support Vector Machine (SVM)
- XGBoost Classifier

---

## 📁 Project Structure

```
Student-Performance-Prediction/
├── data/                          # Datasets
│   ├── student_data.csv           # Raw synthetic data
│   └── student_data_engineered.csv
├── src/                           # Source modules
│   ├── data_generator.py          # Synthetic data generation
│   ├── preprocessing.py           # Cleaning & encoding
│   ├── feature_engineering.py     # Derived features
│   ├── model_training.py          # Train & compare models
│   ├── evaluation.py              # Metrics & charts
│   └── predictor.py               # Single prediction
├── models/                        # Saved model files
├── outputs/                       # Generated charts
├── notebooks/                     # Jupyter notebooks
├── images/                        # README screenshots
├── app.py                         # Streamlit dashboard
├── main.py                        # Full pipeline runner
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/Student-Performance-Prediction.git
cd Student-Performance-Prediction

# 2. Create virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Run the Pipeline

```bash
# Run the complete ML pipeline
python main.py
```

This will:
1. ✅ Generate 1000 synthetic student records
2. ✅ Perform exploratory data analysis
3. ✅ Engineer new features
4. ✅ Train 4 ML models
5. ✅ Evaluate and select the best model
6. ✅ Save model and visualizations

### Launch Dashboard

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

---

## 📊 Features

### Dataset (15+ Features)

| Category | Features |
|---|---|
| **Demographics** | Gender, Age, Parental Education |
| **Academic** | Study Hours, Attendance %, Previous Scores, Failures |
| **Behavioral** | Extracurricular, Internet Access, Tutoring |
| **Personal** | Family Size, Parental Support, Free Time, Health, Sleep |
| **Target** | Final Grade (A/B/C/D/F) |

### Engineered Features
- `study_intensity` — Study hours relative to free time
- `engagement_score` — Composite behavioral metric
- `academic_risk` — High failures + low attendance flag
- `health_sleep_index` — Health × sleep hours

---

## 📈 Sample Outputs

### Grade Distribution
![Grade Distribution](images/grade_distribution.png)

### Model Comparison
![Model Comparison](images/model_comparison.png)

### Feature Importance
![Feature Importance](images/feature_importance.png)

### Confusion Matrices
![Confusion Matrices](images/confusion_matrices.png)

### ROC Curves
![ROC Curves](images/roc_curves.png)

### Correlation Heatmap
![Correlation Heatmap](images/correlation_heatmap.png)

### Study Hours vs Final Score
![Study Hours vs Score](images/study_vs_score.png)

### Attendance by Grade
![Attendance by Grade](images/attendance_by_grade.png)

### Feature Distributions
![Feature Distributions](images/feature_distributions.png)

### Parental Education Impact
![Parental Education Impact](images/parental_education_impact.png)

### Gender Comparison
![Gender Comparison](images/gender_comparison.png)

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-Learn, XGBoost |
| Visualization | Matplotlib, Seaborn, Plotly |
| Dashboard | Streamlit |
| Model Persistence | Joblib |

---

## 🎯 Virtual Simulation

This project uses **synthetic data** to simulate real student records:

- **Realistic distributions**: Study hours follow normal distribution, attendance is clipped to realistic ranges
- **Feature correlations**: Higher parental education → more study hours (built into generation)
- **Composite scoring**: Final score is a weighted combination of all features + random noise
- **Missing data injection**: ~3% missing values simulate real-world data quality issues

This approach is valid because:
1. Real student data is protected by privacy laws (FERPA)
2. The ML pipeline and methodology are identical to real-world usage
3. Synthetic data allows full reproducibility

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit changes (`git commit -m 'Add new feature'`)
4. Push to branch (`git push origin feature/new-feature`)
5. Open a Pull Request

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

**CH S K CHAITANYA**
- GitHub: [@CH-S-K-CHAITANYA](https://github.com/CH-S-K-CHAITANYA)
- LinkedIn: [CH S K CHAITANYA](https://linkedin.com/in/chskchaitanya)

---

> ⭐ Star this repository if you found it helpful!
