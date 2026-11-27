"""
app.py
------
Student Performance Predictor - Streamlit Web Application
Predicts student academic performance (Low, Average, High) using a trained
Decision Tree Classifier based on Attendance, Study Hours/Day, and Previous Scores.
"""

from pathlib import Path
from typing import Any, Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.tree import plot_tree

from train_model import (
    CLASS_ORDER,
    FEATURE_COLUMNS,
    FEATURE_LABELS,
    train_and_evaluate,
)

# ---------------------------------------------------------------------------
# Page Configuration & Minimal Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.25rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #475569;
        margin-bottom: 1.5rem;
    }
    .card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 1.25rem;
        margin-bottom: 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .card-accent-blue {
        border-left: 4px solid #2563EB;
    }
    .card-accent-purple {
        border-left: 4px solid #7C3AED;
    }
    .metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #2563EB;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        text-align: center;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .metric-label {
        font-size: 0.85rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        font-size: 1.85rem;
        font-weight: 700;
        color: #1E293B;
        margin-top: 0.25rem;
    }
    .prediction-banner {
        border-radius: 10px;
        padding: 1.5rem;
        text-align: center;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .pred-low {
        background-color: #FEF2F2;
        border: 1px solid #FECACA;
        color: #991B1B;
    }
    .pred-avg {
        background-color: #EFF6FF;
        border: 1px solid #BFDBFE;
        color: #1E40AF;
    }
    .pred-high {
        background-color: #F5F3FF;
        border: 1px solid #DDD6FE;
        color: #5B21B6;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = BASE_DIR / "dataset.csv"
DEFAULT_MODEL_PATH = BASE_DIR / "model.pkl"


@st.cache_resource(show_spinner="Training Decision Tree model on dataset...")
def load_pipeline_results(csv_path_str: str) -> Dict[str, Any]:
    """Run and cache the ML training and evaluation pipeline."""
    return train_and_evaluate(
        csv_path=csv_path_str,
        model_path=str(DEFAULT_MODEL_PATH),
        save_model=True,
    )


def ensure_dataset_available() -> str:
    """
    Verify dataset.csv exists. If missing, guide the user to upload a valid CSV
    instead of generating synthetic data.
    """
    if DEFAULT_DATASET_PATH.exists():
        return str(DEFAULT_DATASET_PATH)

    st.warning("`dataset.csv` was not found in the project directory.")
    st.markdown(
        """
        **How to obtain the dataset:**
        1. Download the **Student Performance Factors** dataset (`StudentPerformanceFactors.csv`) from Kaggle or a public mirror.
        2. Rename it to `dataset.csv` and place it in the project folder, **or** upload it below.
        """
    )
    uploaded_file = st.file_uploader("Upload Student Performance CSV", type=["csv"])
    if uploaded_file is not None:
        with open(DEFAULT_DATASET_PATH, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.success("Dataset uploaded successfully! Reloading application...")
        st.rerun()

    st.stop()


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🎓 Student Performance Predictor")
st.sidebar.caption("Decision Tree Classification | Academic ML Project")
st.sidebar.markdown("---")

PAGES = [
    "Home",
    "Student Performance Prediction",
    "Dataset Analysis",
    "Model Evaluation",
    "Decision Tree Visualization",
    "About the Algorithm",
]
selected_page = st.sidebar.radio("Navigation", PAGES)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
    **Model Summary**
    - **Algorithm:** Decision Tree (`gini`)
    - **Features:** Attendance, Study Hours/Day, Previous Scores
    - **Classes:** Low, Average, High
    """
)

# Load dataset & trained model pipeline
csv_path = ensure_dataset_available()
try:
    results = load_pipeline_results(csv_path)
except Exception as exc:
    st.error(f"Error loading or training on dataset: {exc}")
    st.stop()

model = results["model"]
df = results["df"]


# ---------------------------------------------------------------------------
# PAGE 1: HOME
# ---------------------------------------------------------------------------
def render_home() -> None:
    st.markdown('<div class="main-header">Student Performance Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">An Undergraduate Machine Learning Project using Decision Tree Classification</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
            <div class="card card-accent-blue">
                <h4>Project Introduction</h4>
                <p>
                    The <strong>Student Performance Predictor</strong> is a supervised Machine Learning web application
                    built with Python, Scikit-learn, and Streamlit. It analyzes key academic habits—class attendance,
                    daily study hours, and previous examination scores—to classify a student's expected exam performance
                    into <strong>Low</strong>, <strong>Average</strong>, or <strong>High</strong> performance.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="card card-accent-purple">
                <h4>Problem Statement</h4>
                <p>
                    Academic institutions often identify struggling students only after final examinations are graded.
                    Early identification based on measurable behavioral and historical indicators enables timely
                    mentoring, academic support, and personalized study planning.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="card card-accent-purple">
                <h4>Project Objectives</h4>
                <ul>
                    <li>Preprocess a real-world student performance dataset and engineer daily study-hour features.</li>
                    <li>Prevent data leakage by excluding final exam scores from input features.</li>
                    <li>Train and evaluate a <strong>Decision Tree Classifier</strong> using stratified 80/20 splitting.</li>
                    <li>Provide an interactive, transparent web interface for live predictions and model inspection.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="card card-accent-blue">
                <h4>How Machine Learning Is Used</h4>
                <p>
                    We use <strong>Decision Tree Classification</strong> (CART with Gini impurity) to learn
                    interpretable <em>if-else</em> decision rules from <strong>{:,}</strong> student records.
                    Unlike black-box models, every prediction can be traced directly from the root node down
                    to a leaf node.
                </p>
            </div>
            """.format(len(df)),
            unsafe_allow_html=True,
        )

    st.markdown("### Quick Project Overview")
    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        f'<div class="metric-card"><div class="metric-label">Total Records</div><div class="metric-value">{len(df):,}</div></div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        '<div class="metric-card"><div class="metric-label">Input Features</div><div class="metric-value">3</div></div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        '<div class="metric-card"><div class="metric-label">Target Classes</div><div class="metric-value">3</div></div>',
        unsafe_allow_html=True,
    )
    m4.markdown(
        f'<div class="metric-card"><div class="metric-label">Test Accuracy</div><div class="metric-value">{results["accuracy"]*100:.1f}%</div></div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 2: STUDENT PERFORMANCE PREDICTION
# ---------------------------------------------------------------------------
def render_prediction() -> None:
    st.markdown('<div class="main-header">Student Performance Prediction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Enter student details below to predict performance using the trained Decision Tree model.</div>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            attendance = st.slider(
                "Attendance Percentage (%)",
                min_value=0,
                max_value=100,
                value=80,
                step=1,
                help="Percentage of classes attended by the student (0–100%).",
            )

        with col2:
            study_hours = st.number_input(
                "Average Study Hours per Day",
                min_value=0.0,
                max_value=12.0,
                value=3.0,
                step=0.5,
                help="Average number of hours spent studying each day (0.0–12.0 hrs).",
            )

        with col3:
            previous_scores = st.number_input(
                "Previous Examination Marks (0–100)",
                min_value=0,
                max_value=100,
                value=75,
                step=1,
                help="Marks obtained in the previous examination (0–100).",
            )

        submitted = st.form_submit_button("Predict Performance", type="primary", use_container_width=True)

    if submitted:
        if attendance < 0 or attendance > 100 or study_hours < 0 or previous_scores < 0 or previous_scores > 100:
            st.error("Please enter valid values within the allowed ranges.")
            return

        input_df = pd.DataFrame(
            [
                {
                    "Attendance": attendance,
                    "Study_Hours_Per_Day": study_hours,
                    "Previous_Scores": previous_scores,
                }
            ]
        )

        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]
        prob_map = dict(zip(model.classes_, probabilities))

        banner_class = {
            "Low Performance": "pred-low",
            "Average Performance": "pred-avg",
            "High Performance": "pred-high",
        }[prediction]

        st.markdown(
            f"""
            <div class="prediction-banner {banner_class}">
                <div style="font-size: 0.95rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;">
                    Predicted Performance Category
                </div>
                <div style="font-size: 2.1rem; font-weight: 700; margin-top: 0.35rem;">
                    {prediction}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Entered Student Details")
            details_df = pd.DataFrame(
                {
                    "Input Feature": [
                        "Attendance Percentage",
                        "Average Study Hours / Day",
                        "Previous Examination Marks",
                    ],
                    "Entered Value": [
                        f"{attendance}%",
                        f"{study_hours:.1f} hrs/day",
                        f"{previous_scores} / 100",
                    ],
                }
            )
            st.table(details_df)

        with col_right:
            st.markdown("#### Class Probabilities (from Leaf Node)")
            prob_df = pd.DataFrame(
                {
                    "Category": CLASS_ORDER,
                    "Probability": [f"{prob_map.get(c, 0.0) * 100:.1f}%" for c in CLASS_ORDER],
                }
            )
            st.table(prob_df)


# ---------------------------------------------------------------------------
# PAGE 3: DATASET ANALYSIS
# ---------------------------------------------------------------------------
def render_dataset_analysis() -> None:
    st.markdown('<div class="main-header">Dataset Analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Exploratory analysis of the Student Performance Factors dataset.</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3 = st.columns(3)
    m1.markdown(
        f'<div class="metric-card"><div class="metric-label">Total Student Records</div><div class="metric-value">{len(df):,}</div></div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        f'<div class="metric-card"><div class="metric-label">Average Attendance</div><div class="metric-value">{df["Attendance"].mean():.1f}%</div></div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        f'<div class="metric-card"><div class="metric-label">Avg Study Hours / Day</div><div class="metric-value">{df["Study_Hours_Per_Day"].mean():.2f} hrs</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("### Dataset Preview (First 10 Rows)")
    display_cols = ["Attendance", "Study_Hours_Per_Day", "Previous_Scores", "Exam_Score", "Performance_Category"]
    st.dataframe(df[display_cols].head(10), use_container_width=True)

    st.info(
        "**Target Categorization Rule:** `Low Performance` (Exam_Score ≤ 65), "
        "`Average Performance` (66 ≤ Exam_Score ≤ 69), `High Performance` (Exam_Score ≥ 70). "
        "`Exam_Score` is excluded from model inputs to prevent data leakage."
    )

    sns.set_style("whitegrid")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Performance Category Distribution")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        counts = df["Performance_Category"].value_counts().reindex(CLASS_ORDER)
        colors = ["#EF4444", "#2563EB", "#7C3AED"]
        bars = ax1.bar(counts.index, counts.values, color=colors, edgecolor="#1E293B", linewidth=0.5)
        ax1.set_ylabel("Number of Students")
        ax1.set_title("Distribution of Performance Categories")
        for bar in bars:
            height = bar.get_height()
            ax1.annotate(f"{int(height)}", xy=(bar.get_x() + bar.get_width() / 2, height),
                         xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9)
        plt.xticks(rotation=10)
        st.pyplot(fig1)
        plt.close(fig1)

    with col2:
        st.markdown("#### Attendance Distribution")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.histplot(df["Attendance"], bins=20, kde=True, color="#2563EB", ax=ax2)
        ax2.set_xlabel("Attendance (%)")
        ax2.set_ylabel("Count")
        ax2.set_title("Student Attendance Distribution")
        st.pyplot(fig2)
        plt.close(fig2)

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### Study Hours per Day Distribution")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        sns.histplot(df["Study_Hours_Per_Day"], bins=20, kde=True, color="#7C3AED", ax=ax3)
        ax3.set_xlabel("Average Study Hours / Day")
        ax3.set_ylabel("Count")
        ax3.set_title("Daily Study Hours Distribution")
        st.pyplot(fig3)
        plt.close(fig3)

    with col4:
        st.markdown("#### Previous Examination Scores Distribution")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.histplot(df["Previous_Scores"], bins=20, kde=True, color="#4F46E5", ax=ax4)
        ax4.set_xlabel("Previous Examination Scores")
        ax4.set_ylabel("Count")
        ax4.set_title("Previous Scores Distribution")
        st.pyplot(fig4)
        plt.close(fig4)


# ---------------------------------------------------------------------------
# PAGE 4: MODEL EVALUATION
# ---------------------------------------------------------------------------
def render_model_evaluation() -> None:
    st.markdown('<div class="main-header">Model Evaluation</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="sub-header">Performance metrics computed on the held-out 20% test set ({len(results["X_test"]):,} students).</div>',
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(
        f'<div class="metric-card"><div class="metric-label">Accuracy</div><div class="metric-value">{results["accuracy"]*100:.2f}%</div></div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        f'<div class="metric-card"><div class="metric-label">Precision (Weighted)</div><div class="metric-value">{results["precision"]*100:.2f}%</div></div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        f'<div class="metric-card"><div class="metric-label">Recall (Weighted)</div><div class="metric-value">{results["recall"]*100:.2f}%</div></div>',
        unsafe_allow_html=True,
    )
    m4.markdown(
        f'<div class="metric-card"><div class="metric-label">F1-Score (Weighted)</div><div class="metric-value">{results["f1"]*100:.2f}%</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Confusion Matrix Heatmap")
        fig_cm, ax_cm = plt.subplots(figsize=(6, 4.5))
        sns.heatmap(
            results["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Low", "Average", "High"],
            yticklabels=["Low", "Average", "High"],
            ax=ax_cm,
        )
        ax_cm.set_xlabel("Predicted Category")
        ax_cm.set_ylabel("Actual Category")
        ax_cm.set_title("Test Set Confusion Matrix")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with col2:
        st.markdown("### Feature Importance")
        fi_df = results["feature_importance"]
        fig_fi, ax_fi = plt.subplots(figsize=(6, 4.5))
        sns.barplot(data=fi_df, x="Importance", y="Feature", palette=["#2563EB", "#7C3AED", "#6366F1"], ax=ax_fi)
        ax_fi.set_xlim(0, max(fi_df["Importance"]) * 1.15)
        ax_fi.set_title("Decision Tree Feature Importances (Gini)")
        for index, value in enumerate(fi_df["Importance"]):
            ax_fi.text(value + 0.01, index, f"{value:.3f}", va="center")
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    st.markdown("### Classification Report")
    report_df = pd.DataFrame(results["classification_report_dict"]).transpose()
    st.dataframe(report_df.style.format("{:.3f}", subset=["precision", "recall", "f1-score"]), use_container_width=True)

    st.markdown("### What These Metrics Mean")
    st.markdown(
        """
        - **Accuracy:** The overall percentage of test students whose performance category was predicted correctly.
        - **Precision:** Out of all students predicted to be in a given category (e.g., *High Performance*), how many actually belong to that category.
        - **Recall:** Out of all students who truly belong to a category, how many the model successfully identified.
        - **F1-Score:** The harmonic mean of Precision and Recall, balancing false positives and false negatives.
        - **Confusion Matrix:** A table comparing actual labels (rows) against predicted labels (columns) to show where misclassifications occur.
        """
    )


# ---------------------------------------------------------------------------
# PAGE 5: DECISION TREE VISUALIZATION
# ---------------------------------------------------------------------------
def render_tree_visualization() -> None:
    st.markdown('<div class="main-header">Decision Tree Visualization</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Visual inspection of the actual trained Scikit-learn Decision Tree Classifier.</div>',
        unsafe_allow_html=True,
    )

    depth_option = st.radio(
        "Display Depth",
        ["Top 3 Levels (Clear Overview)", "Full Trained Tree (Depth 5)"],
        horizontal=True,
    )
    plot_depth = 3 if "Top 3" in depth_option else None

    fig, ax = plt.subplots(figsize=(22, 10) if plot_depth is None else (18, 8))
    plot_tree(
        model,
        max_depth=plot_depth,
        feature_names=[FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
        class_names=model.classes_,
        filled=True,
        rounded=True,
        fontsize=9 if plot_depth is None else 10,
        ax=ax,
    )
    st.pyplot(fig)
    plt.close(fig)

    # Extract actual root node details dynamically from the trained model
    tree = model.tree_
    root_feature = FEATURE_LABELS[FEATURE_COLUMNS[tree.feature[0]]]
    root_threshold = tree.threshold[0]

    st.markdown("### How to Read This Decision Tree")
    st.markdown(
        f"""
        - **Root Node (Top Box):** The starting point of the tree containing all {len(results['X_train']):,} training samples.
          Our trained model splits first on **`{root_feature} <= {root_threshold:.2f}`**, because this split achieves the largest reduction in Gini impurity.
        - **Decision (Internal) Nodes:** Intermediate boxes that test a feature condition (e.g., `Average Study Hours / Day <= ...`).
          If the condition is **True**, follow the **left** branch; if **False**, follow the **right** branch.
        - **Splitting Conditions:** Thresholds chosen automatically during training to separate Low, Average, and High performers as cleanly as possible.
        - **Leaf Nodes (Bottom Boxes):** Terminal nodes with no further splits. They show `samples` (training records reaching that leaf), `value` (class counts), and `class` (the predicted performance category).
        """
    )


# ---------------------------------------------------------------------------
# PAGE 6: ABOUT THE ALGORITHM
# ---------------------------------------------------------------------------
def render_about_algorithm() -> None:
    st.markdown('<div class="main-header">About the Algorithm</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Beginner-friendly guide to Decision Tree Classification and its mathematics.</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        ### 1. What is a Decision Tree?
        A **Decision Tree** is a supervised Machine Learning algorithm used for both classification and regression.
        It models decisions in a tree-like flowchart structure where each internal node tests a feature,
        each branch represents the outcome of that test, and each leaf node holds a final class prediction.

        ### 2. How Does It Work?
        1. Start at the **Root Node** with the entire training dataset.
        2. Evaluate all features (`Attendance`, `Study_Hours_Per_Day`, `Previous_Scores`) and possible thresholds.
        3. Select the split that creates the purest child groups (lowest impurity / highest information gain).
        4. Repeat recursively on each child node until a stopping rule is reached (e.g., `max_depth=5` or `min_samples_leaf=20`).

        ### 3. Node Terminology
        - **Root Node:** The topmost node representing the entire dataset before any split.
        - **Internal (Decision) Nodes:** Nodes that split data further based on a feature threshold.
        - **Leaf (Terminal) Nodes:** End nodes that do not split further and output the predicted class.
        """
    )

    st.markdown("### 4. Mathematical Formulas")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Gini Impurity** (used by our model):")
        st.latex(r"Gini(D) = 1 - \sum_{i=1}^{C} p_i^2")
        st.caption("Where $p_i$ is the proportion of class $i$ samples in node $D$, and $C=3$ classes. Gini = 0 means a completely pure node.")

    with col2:
        st.markdown("**Entropy & Information Gain:**")
        st.latex(r"Entropy(D) = -\sum_{i=1}^{C} p_i \log_2(p_i)")
        st.latex(r"IG(D, A) = Impurity(D) - \sum_{v \in \{L, R\}} \frac{|D_v|}{|D|} Impurity(D_v)")
        st.caption("Information Gain measures how much a split on feature $A$ reduces impurity.")

    st.markdown("### 5. Advantages and Limitations")
    adv_col, lim_col = st.columns(2)
    with adv_col:
        st.markdown(
            """
            <div class="card card-accent-blue">
                <h4>Advantages</h4>
                <ul>
                    <li>Easy to understand, visualize, and explain in a viva.</li>
                    <li>No feature scaling (normalization/standardization) required.</li>
                    <li>Captures non-linear relationships between features.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with lim_col:
        st.markdown(
            """
            <div class="card card-accent-purple">
                <h4>Limitations</h4>
                <ul>
                    <li>Prone to overfitting if tree depth is unconstrained (mitigated here with <code>max_depth=5</code> and <code>min_samples_leaf=20</code>).</li>
                    <li>Sensitive to small variations in training data.</li>
                    <li>Single trees can be less accurate than ensembles like Random Forests.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ---------------------------------------------------------------------------
# Route to Selected Page
# ---------------------------------------------------------------------------
if selected_page == "Home":
    render_home()
elif selected_page == "Student Performance Prediction":
    render_prediction()
elif selected_page == "Dataset Analysis":
    render_dataset_analysis()
elif selected_page == "Model Evaluation":
    render_model_evaluation()
elif selected_page == "Decision Tree Visualization":
    render_tree_visualization()
elif selected_page == "About the Algorithm":
    render_about_algorithm()

