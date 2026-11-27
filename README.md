# Student Performance Predictor

An undergraduate Machine Learning academic project that predicts student academic performance (**Low Performance**, **Average Performance**, or **High Performance**) using **Decision Tree Classification** and an interactive **Streamlit** web dashboard.

## Project Structure

```
Mannat/
├── .streamlit/
│   └── config.toml        # Clean light theme with blue & purple accents
├── app.py                 # Multi-page Streamlit web application
├── train_model.py         # Complete ML pipeline (preprocessing, training, evaluation)
├── dataset.csv            # Student Performance Factors dataset (6,607 records)
├── model.pkl              # Saved DecisionTreeClassifier model
├── decision_tree.png      # Exported Decision Tree visualization
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

## Features & Target Categories

- **Input Features (3):**
  1. `Attendance` (%)
  2. `Study_Hours_Per_Day` (derived as `Hours_Studied / 7.0`)
  3. `Previous_Scores` (0–100)
- **Target Variable (`Performance_Category`):** Derived from `Exam_Score` (which is excluded from inputs to prevent data leakage):
  - **Low Performance:** `Exam_Score <= 65`
  - **Average Performance:** `66 <= Exam_Score <= 69`
  - **High Performance:** `Exam_Score >= 70`

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Run the ML pipeline script directly:**
   ```bash
   python3 train_model.py
   ```
   This prints dataset stats, trains the `DecisionTreeClassifier`, displays evaluation metrics, and saves `model.pkl` and `decision_tree.png`.

3. **Launch the Streamlit web app:**
   ```bash
   streamlit run app.py
   ```
   *(If `streamlit` is not on your `PATH`, run `python3 -m streamlit run app.py`.)*

