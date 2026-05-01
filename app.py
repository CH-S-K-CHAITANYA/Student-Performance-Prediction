"""
app.py — Streamlit Dashboard for Student Performance Prediction
===============================================================
Interactive UI with:
  - Data overview & statistics
  - EDA visualizations
  - Model comparison
  - Live prediction for new students
  - Feature importance
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib

# ──────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }
    .main-header p {
        font-size: 1.1rem;
        opacity: 0.9;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #e0e0e0;
    }
    .metric-card h3 {
        font-size: 2rem;
        color: #2c3e50;
        margin: 0;
    }
    .metric-card p {
        color: #7f8c8d;
        font-size: 0.9rem;
        margin: 0;
    }
    
    .grade-badge {
        display: inline-block;
        padding: 0.8rem 2rem;
        border-radius: 50px;
        font-size: 2.5rem;
        font-weight: 700;
        color: white;
        text-align: center;
    }
    .grade-A { background: linear-gradient(135deg, #00b09b, #96c93d); }
    .grade-B { background: linear-gradient(135deg, #2193b0, #6dd5ed); }
    .grade-C { background: linear-gradient(135deg, #f7971e, #ffd200); }
    .grade-D { background: linear-gradient(135deg, #eb3349, #f45c43); }
    .grade-F { background: linear-gradient(135deg, #c31432, #240b36); }
    
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 10px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🎓 Student Performance Prediction System</h1>
    <p>ML-powered analytics for predicting and understanding student academic outcomes</p>
</div>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Load Data & Models
# ──────────────────────────────────────────────
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("data/student_data.csv")
        return df
    except FileNotFoundError:
        st.error("Dataset not found. Run `python main.py` first.")
        st.stop()

@st.cache_resource
def load_model():
    try:
        model = joblib.load("models/best_model.pkl")
        scaler = joblib.load("models/scaler.pkl")
        encoders = joblib.load("models/encoders.pkl")
        return model, scaler, encoders
    except FileNotFoundError:
        return None, None, None

df = load_data()
model, scaler, encoders = load_model()

# ──────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔧 Settings")
    st.markdown("---")
    st.markdown(f"**Dataset:** {len(df)} students")
    st.markdown(f"**Features:** {df.shape[1]} columns")
    if model:
        st.markdown(f"**Model:** {type(model).__name__}")
    st.markdown("---")
    st.markdown("### 📖 About")
    st.markdown(
        "This system uses ML to predict student grades "
        "based on study habits, attendance, and personal factors."
    )

# ──────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "📈 EDA", "🤖 Models", "🎯 Predict", "📋 Data"
])

# ──────────────────────────────────────────────
# Tab 1: Overview
# ──────────────────────────────────────────────
with tab1:
    st.markdown("## Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <h3>{len(df)}</h3>
            <p>Total Students</p>
        </div>""", unsafe_allow_html=True)
    with col2:
        avg_score = df["final_score"].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>{avg_score:.1f}</h3>
            <p>Average Score</p>
        </div>""", unsafe_allow_html=True)
    with col3:
        pass_rate = (df["final_grade"].isin(["A", "B", "C"])).mean() * 100
        st.markdown(f"""
        <div class="metric-card">
            <h3>{pass_rate:.0f}%</h3>
            <p>Pass Rate (C+)</p>
        </div>""", unsafe_allow_html=True)
    with col4:
        top_rate = (df["final_grade"] == "A").mean() * 100
        st.markdown(f"""
        <div class="metric-card">
            <h3>{top_rate:.0f}%</h3>
            <p>Top Performers (A)</p>
        </div>""", unsafe_allow_html=True)
    
    st.markdown("---")
    
    col_left, col_right = st.columns(2)
    with col_left:
        grade_counts = df["final_grade"].value_counts().reindex(["A","B","C","D","F"], fill_value=0)
        colors_map = {"A": "#2ecc71", "B": "#3498db", "C": "#f1c40f", "D": "#e67e22", "F": "#e74c3c"}
        fig = go.Figure(data=[go.Bar(
            x=grade_counts.index, y=grade_counts.values,
            marker_color=[colors_map[g] for g in grade_counts.index],
            text=grade_counts.values, textposition="auto",
        )])
        fig.update_layout(title="Grade Distribution", xaxis_title="Grade",
                         yaxis_title="Count", template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)
    
    with col_right:
        fig = px.pie(df, names="final_grade", title="Grade Proportions",
                     color="final_grade",
                     color_discrete_map=colors_map,
                     category_orders={"final_grade": ["A","B","C","D","F"]})
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

# ──────────────────────────────────────────────
# Tab 2: EDA
# ──────────────────────────────────────────────
with tab2:
    st.markdown("## Exploratory Data Analysis")
    
    eda_choice = st.selectbox("Select Visualization", [
        "Study Hours vs Score", "Attendance by Grade",
        "Correlation Heatmap", "Feature Distributions",
        "Parental Education Impact", "Gender Comparison"
    ])
    
    if eda_choice == "Study Hours vs Score":
        scatter_df = df.dropna(subset=["study_hours_per_week", "final_score", "attendance_pct"])
        fig = px.scatter(scatter_df, x="study_hours_per_week", y="final_score",
                        color="final_grade", size="attendance_pct",
                        color_discrete_map=colors_map,
                        title="Study Hours vs Final Score",
                        hover_data=["attendance_pct", "previous_scores"])
        fig.update_layout(template="plotly_white", height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    elif eda_choice == "Attendance by Grade":
        fig = px.box(df, x="final_grade", y="attendance_pct",
                    color="final_grade", color_discrete_map=colors_map,
                    category_orders={"final_grade": ["A","B","C","D","F"]},
                    title="Attendance Distribution by Grade")
        fig.update_layout(template="plotly_white", height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    elif eda_choice == "Correlation Heatmap":
        numeric = df.select_dtypes(include=[np.number])
        corr = numeric.corr()
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdYlGn",
                       title="Feature Correlation Heatmap", aspect="auto")
        fig.update_layout(height=600)
        st.plotly_chart(fig, use_container_width=True)
    
    elif eda_choice == "Feature Distributions":
        feat = st.selectbox("Select Feature", [
            "study_hours_per_week", "attendance_pct", "previous_scores",
            "sleep_hours", "absences", "final_score"
        ])
        fig = px.histogram(df, x=feat, nbins=30, color="final_grade",
                          color_discrete_map=colors_map,
                          title=f"Distribution of {feat.replace('_',' ').title()}")
        fig.update_layout(template="plotly_white", height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    elif eda_choice == "Parental Education Impact":
        order = ["None", "Primary", "Secondary", "Higher", "Graduate"]
        means = df.groupby("parental_education")["final_score"].mean().reindex(order)
        fig = go.Figure(data=[go.Bar(
            x=means.index, y=means.values,
            marker_color=px.colors.sequential.Blues_r[:len(order)],
            text=[f"{v:.1f}" for v in means.values], textposition="auto"
        )])
        fig.update_layout(title="Average Score by Parental Education",
                         template="plotly_white", height=500)
        st.plotly_chart(fig, use_container_width=True)
    
    elif eda_choice == "Gender Comparison":
        fig = px.histogram(df, x="final_grade", color="gender",
                          barmode="group",
                          category_orders={"final_grade": ["A","B","C","D","F"]},
                          title="Grade Distribution by Gender")
        fig.update_layout(template="plotly_white", height=500)
        st.plotly_chart(fig, use_container_width=True)

# ──────────────────────────────────────────────
# Tab 3: Models
# ──────────────────────────────────────────────
with tab3:
    st.markdown("## Model Performance")
    
    if model:
        st.success(f"**Active Model:** {type(model).__name__}")
        
        # Show saved charts
        chart_files = {
            "Model Comparison": "outputs/model_comparison.png",
            "Confusion Matrices": "outputs/confusion_matrices.png",
            "Feature Importance": "outputs/feature_importance.png",
            "ROC Curves": "outputs/roc_curves.png",
        }
        for title, path in chart_files.items():
            if os.path.exists(path):
                st.markdown(f"### {title}")
                st.image(path)
    else:
        st.warning("No model found. Run `python main.py` first.")

# ──────────────────────────────────────────────
# Tab 4: Predict
# ──────────────────────────────────────────────
with tab4:
    st.markdown("## 🎯 Predict Student Performance")
    st.markdown("Enter student details below to get a grade prediction.")
    
    if model is None:
        st.warning("No model found. Run `python main.py` first.")
    else:
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("#### Demographics")
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.slider("Age", 15, 22, 18)
            parental_edu = st.selectbox("Parental Education",
                ["None", "Primary", "Secondary", "Higher", "Graduate"])
            family = st.selectbox("Family Size",
                ["Small (≤3)", "Medium (4-5)", "Large (>5)"])
            support = st.selectbox("Parental Support", ["Low", "Medium", "High"])
        
        with col2:
            st.markdown("#### Academic")
            study = st.slider("Study Hours/Week", 0.0, 40.0, 15.0, 0.5)
            attendance = st.slider("Attendance %", 10.0, 100.0, 75.0, 1.0)
            prev_scores = st.slider("Previous Scores", 0.0, 100.0, 60.0, 1.0)
            failures = st.selectbox("Past Failures", [0, 1, 2, 3])
        
        with col3:
            st.markdown("#### Lifestyle")
            extra = st.selectbox("Extracurricular", ["Yes", "No"])
            internet = st.selectbox("Internet Access", ["Yes", "No"])
            tutor = st.selectbox("Tutoring", ["Yes", "No"])
            free = st.slider("Free Time (1-5)", 1, 5, 3)
            health = st.slider("Health (1-5)", 1, 5, 4)
            absences = st.slider("Absences", 0, 30, 3)
            sleep = st.slider("Sleep Hours", 3.0, 12.0, 7.5, 0.5)
        
        if st.button("🔮 Predict Grade", type="primary", use_container_width=True):
            from predictor import StudentPredictor
            predictor = StudentPredictor()
            student = {
                "gender": gender, "age": age,
                "parental_education": parental_edu,
                "study_hours_per_week": study,
                "attendance_pct": attendance,
                "previous_scores": prev_scores,
                "failures": failures,
                "extracurricular": extra,
                "internet_access": internet,
                "tutoring": tutor,
                "family_size": family,
                "parental_support": support,
                "free_time": free, "health": health,
                "absences": absences, "sleep_hours": sleep,
            }
            result = predictor.predict(student)
            grade = result["predicted_grade"]
            conf = result["confidence"]
            
            st.markdown("---")
            col_res1, col_res2 = st.columns([1, 2])
            with col_res1:
                st.markdown(f"""
                <div style="text-align:center; padding: 2rem;">
                    <div class="grade-badge grade-{grade}">{grade}</div>
                    <p style="margin-top:1rem; font-size:1.2rem; color:#555;">
                        Confidence: <b>{conf:.1%}</b>
                    </p>
                </div>""", unsafe_allow_html=True)
            
            with col_res2:
                if result["probabilities"]:
                    prob_df = pd.DataFrame([result["probabilities"]])
                    fig = go.Figure(data=[go.Bar(
                        x=list(result["probabilities"].keys()),
                        y=list(result["probabilities"].values()),
                        marker_color=[colors_map.get(g, "#999")
                                     for g in result["probabilities"].keys()],
                        text=[f"{v:.1%}" for v in result["probabilities"].values()],
                        textposition="auto",
                    )])
                    fig.update_layout(title="Grade Probabilities",
                                     yaxis_title="Probability",
                                     template="plotly_white", height=350)
                    st.plotly_chart(fig, use_container_width=True)

# ──────────────────────────────────────────────
# Tab 5: Data
# ──────────────────────────────────────────────
with tab5:
    st.markdown("## 📋 Raw Data Explorer")
    st.dataframe(df, use_container_width=True, height=500)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Statistics")
        st.dataframe(df.describe().round(2))
    with col2:
        st.markdown("### Missing Values")
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if len(missing) > 0:
            st.dataframe(missing.to_frame("Missing Count"))
        else:
            st.success("No missing values!")
