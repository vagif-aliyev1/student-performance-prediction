# Student Performance Prediction (End-to-End ML Workflow)

An end-to-end data cleaning, exploratory data analysis, and machine learning regression project built in Python to predict student academic performance (`performance_index`) from a real-world noisy dataset (~10,000 records).

---

## Project Objective
Real-world datasets rarely come ready for modeling. The goal of this project is to:
1. Clean and preprocess a messy dataset containing duplicates, missing values, inconsistent entries, and unstandardized column names.
2. Explore key relationships between study habits and academic performance.
3. Train, evaluate, and compare **Linear Regression** and **Random Forest Regressor** models to accurately predict a student's `performance_index`.

---

## Dataset Overview
- **Source File:** `student_performance_dirty.csv`
- **Initial Shape:** 10,005 rows × 7 columns
- **Cleaned Shape:** 9,954 rows × 8 columns (including generated `student_id`)

### Feature Descriptions
| Column Name | Description | Type |
| :--- | :--- | :--- |
| `student_id` | Unique identifier generated per student (`S00001` – `S09954`) | Categorical (ID) |
| `Hours_studied` | Total hours spent studying | Numeric (Float) |
| `Previous_scores` | Scores obtained in previous exams | Numeric (Integer) |
| `extra_activities` | Participation in extracurricular activities (`1` = Yes, `0` = No) | Binary |
| `sleep_hours` | Average daily sleep hours | Numeric (Float) |
| `sample_question_practiced` | Number of sample question papers practiced | Numeric (Integer) |
| `Notes` | Study note quality indicator (`1` = excellent, `0` = review) | Binary |
| `performance_index` | **Target Variable** — Overall student performance score (10 – 100) | Numeric (Float) |

---

## Data Cleaning & Preprocessing Pipeline
1. **Column Standardization:** Renamed raw columns into a clean, consistent format (`Hours_studied`, `Previous_scores`, `extra_activities`, `sleep_hours`, `sample_question_practiced`, `performance_index`, `Notes`).
2. **Deduplication:** Removed duplicate rows before and after imputation (`10,005` → `9,954` unique records).
3. **Handling Missing & Invalid Values:**
   - Replaced `1,030` missing/zero values in `Hours_studied` with the column median (`5.0`).
   - Imputed `496` missing values in `sleep_hours` using the column median (`7.0`).
   - Cleaned anomalous entries in `extra_activities`.
4. **Categorical Encoding:**
   - Mapped `extra_activities`: `Yes` → `1`, `No` → `0`
   - Mapped `Notes`: `excellent` → `1`, `review` → `0`
5. **Feature Engineering:** Created a sequential `student_id` column (`S00001` to `S09954`) for record tracking.

---

## Exploratory Data Analysis (EDA)
- Visualized the relationship between `Hours_studied` and `performance_index` using scatter plots, confirming a clear positive trend between study duration and exam outcomes.
- Verified summary statistics (`mean`, `median`, `std`, quartiles) across all features to confirm clean distributions after imputation.

---

## Modeling & Evaluation
The cleaned dataset (`9,954` rows) was split into **80% training** and **20% testing** sets (`random_state=42`). Two regression algorithms were trained and evaluated using **$R^2$ Score**, **Root Mean Squared Error (RMSE)**, and **Mean Absolute Error (MAE)**:

| Model | $R^2$ Score | RMSE | MAE |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | **0.97** | **3.21** | **2.20** |
| **Random Forest Regressor** | 0.96 | 3.63 | 2.60 |

### Key Takeaways
- **Linear Regression** outperformed Random Forest across all three metrics ($R^2 = 0.97$, $\text{RMSE} = 3.21$, $\text{MAE} = 2.20$), showing that the underlying relationship between the features and `performance_index` is strongly linear.
- **Inference Testing:** Tested the trained model on unseen synthetic student profiles (e.g., 8 study hours, 75 previous score, 6 sleep hours, 10 practice papers → predicted performance index of **~70.65**).

---

## Project Structure
```text
student-performance-prediction/
├── studentML_2.ipynb              # Full Jupyter Notebook (Cleaning, EDA, Modeling)
├── student_performance_dirty.csv  # Raw dataset
└── README.md                      # Project documentation