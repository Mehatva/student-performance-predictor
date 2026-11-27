"""
train_model.py
--------------
Student Performance Predictor - Decision Tree Classification Pipeline

This script implements the complete Machine Learning pipeline:
1. Load the dataset using Pandas
2. Display the first few rows
3. Check and handle missing values
4. Select Attendance, Study Hours per Day, and Previous Scores as input features
5. Categorize Exam_Score into Low, Average, and High Performance (target variable)
6. Perform stratified train-test split (80% train, 20% test, random_state=42)
7. Train a DecisionTreeClassifier
8. Generate predictions on the test set
9. Calculate Accuracy, Precision, Recall, and F1-score
10. Generate Confusion Matrix and Classification Report
11. Extract Feature Importances
12. Save the trained model to model.pkl and visualize the Decision Tree
"""

import pickle
from pathlib import Path
from typing import Any, Dict, Tuple

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

CLASS_ORDER = ["Low Performance", "Average Performance", "High Performance"]
FEATURE_COLUMNS = ["Attendance", "Study_Hours_Per_Day", "Previous_Scores"]
FEATURE_LABELS = {
    "Attendance": "Attendance (%)",
    "Study_Hours_Per_Day": "Average Study Hours / Day",
    "Previous_Scores": "Previous Examination Scores",
}
RANDOM_STATE = 42


def categorize_exam_score(score: float) -> str:
    """
    Convert numeric Exam_Score into three performance categories.

    Thresholds are chosen based on the Student Performance Factors dataset
    distribution (range 55-101, median 67):
      - Low Performance:     Exam_Score <= 65
      - Average Performance: 66 <= Exam_Score <= 69
      - High Performance:    Exam_Score >= 70
    """
    if score <= 65:
        return "Low Performance"
    elif score <= 69:
        return "Average Performance"
    return "High Performance"


def load_and_preprocess_data(csv_path: str = "dataset.csv") -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Load the CSV dataset, handle missing values, engineer Study_Hours_Per_Day,
    and separate features (X) and target (y).

    Note: Exam_Score is ONLY used to derive the target category and is never
    included in X, preventing data leakage.
    """
    df = pd.read_csv(csv_path)

    required_raw_cols = ["Attendance", "Hours_Studied", "Previous_Scores", "Exam_Score"]
    missing_cols = [col for col in required_raw_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # Drop rows where the target score is missing
    df = df.dropna(subset=["Exam_Score"]).copy()

    # Convert weekly Hours_Studied to daily average study hours
    df["Study_Hours_Per_Day"] = (df["Hours_Studied"] / 7.0).round(2)

    # Handle any missing values in numeric input features using median imputation
    for col in FEATURE_COLUMNS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    # Create target categories from Exam_Score
    df["Performance_Category"] = df["Exam_Score"].apply(categorize_exam_score)

    X = df[FEATURE_COLUMNS]
    y = df["Performance_Category"]

    return X, y, df


def train_and_evaluate(
    csv_path: str = "dataset.csv",
    model_path: str = "model.pkl",
    save_model: bool = True,
) -> Dict[str, Any]:
    """
    Run the full training and evaluation pipeline and return all artifacts
    needed for reporting and the Streamlit dashboard.
    """
    X, y, df = load_and_preprocess_data(csv_path)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=5,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    report_dict = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, y_pred, labels=CLASS_ORDER, zero_division=0
    )

    feature_importance_df = pd.DataFrame(
        {
            "Feature": [FEATURE_LABELS[col] for col in FEATURE_COLUMNS],
            "Column": FEATURE_COLUMNS,
            "Importance": model.feature_importances_,
        }
    ).sort_values(by="Importance", ascending=False)

    if save_model:
        with open(model_path, "wb") as f:
            pickle.dump(model, f)

    return {
        "model": model,
        "df": df,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "classification_report_dict": report_dict,
        "classification_report_text": report_text,
        "feature_importance": feature_importance_df,
    }


def main() -> None:
    base_dir = Path(__file__).resolve().parent
    csv_path = str(base_dir / "dataset.csv")
    model_path = str(base_dir / "model.pkl")

    print("=" * 60)
    print("STUDENT PERFORMANCE PREDICTOR - ML PIPELINE")
    print("=" * 60)

    # Step 1 & 2: Load and preview
    raw_df = pd.read_csv(csv_path)
    print(f"\n[1] Dataset loaded successfully. Shape: {raw_df.shape}")
    print("\n[2] First 5 rows (selected columns):")
    print(raw_df[["Attendance", "Hours_Studied", "Previous_Scores", "Exam_Score"]].head())

    # Step 3: Missing values
    print("\n[3] Missing values in required columns:")
    print(raw_df[["Attendance", "Hours_Studied", "Previous_Scores", "Exam_Score"]].isnull().sum())

    # Steps 4 - 11: Train and evaluate
    results = train_and_evaluate(csv_path=csv_path, model_path=model_path, save_model=True)
    df = results["df"]

    print("\n[4-5] Target Category Distribution:")
    print(df["Performance_Category"].value_counts())

    print(f"\n[6] Train size: {len(results['X_train'])}, Test size: {len(results['X_test'])}")
    print("[7-9] Test Set Evaluation Metrics:")
    print(f"  Accuracy : {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"  Precision: {results['precision']:.4f}")
    print(f"  Recall   : {results['recall']:.4f}")
    print(f"  F1-Score : {results['f1']:.4f}")

    print("\n[10] Confusion Matrix (rows=Actual, cols=Predicted):")
    print(pd.DataFrame(results["confusion_matrix"], index=CLASS_ORDER, columns=CLASS_ORDER))

    print("\nClassification Report:")
    print(results["classification_report_text"])

    print("[11] Feature Importances:")
    print(results["feature_importance"][["Feature", "Importance"]].to_string(index=False))

    # Step 12: Save decision tree plot
    fig, ax = plt.subplots(figsize=(24, 12))
    plot_tree(
        results["model"],
        feature_names=[FEATURE_LABELS[c] for c in FEATURE_COLUMNS],
        class_names=results["model"].classes_,
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Trained Decision Tree Classifier (max_depth=5)", fontsize=16, fontweight="bold")
    tree_img_path = base_dir / "decision_tree.png"
    fig.savefig(tree_img_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\n[12] Model saved to: {model_path}")
    print(f"     Decision Tree plot saved to: {tree_img_path}")


if __name__ == "__main__":
    main()

