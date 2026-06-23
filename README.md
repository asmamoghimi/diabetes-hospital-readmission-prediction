# Hospital Readmission Prediction (Diabetic Patients)

BUas Block B, Year 1 ("Creative Brief / DataLab") individual project, Dec 2024. Uses the UCI "Diabetes 130-US hospitals for years 1999-2008" dataset to explore whether a patient will be readmitted to hospital, applying regression, classification, and clustering, with a Python+SQL exploratory data analysis pass and a from-scratch math-for-ML component.

> Individual project, completed within a class cohort at Breda University of Applied Sciences.

## Business Case

The goal is to understand and forecast hospital readmissions using three patient-history features: `number_inpatient` (past inpatient admissions), `number_diagnoses` (number of recorded medical conditions), and `number_emergency`/`time_in_hospital` (emergency visits / length of stay). The intuition: patients with more prior admissions, more diagnoses, or longer stays are more likely to need further care, so a model that flags this early could help hospitals prioritize follow-up and reduce avoidable readmissions.

## Dataset

[UCI Diabetes 130-US hospitals for years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) — a public, de-identified benchmark dataset (no real patient-identifying information), widely used in healthcare ML research.

- **101,766 encounters, 50 columns.** Target: `readmitted` (`<30`, `>30`, `NO`).
- Gender split: 54,708 Female / 47,055 Male / 3 Unknown. No duplicate rows.
- Missing data: `weight` ~100% missing, `max_glu_serum` ~94.8% missing, `A1Cresult` ~83.3% missing — all three excluded from modeling.
- Severe class imbalance in the target: in a typical 20% test split (20,354 rows), `NO` accounts for ~10,973, `>30` for ~7,109, and `<30` for only ~2,272 — this turns out to be the central challenge of the whole project (see Classification below).

## Methodology

### 1. Exploratory Data Analysis (SQL + Python)

Wrote SQL queries against a normalized relational version of the dataset (`encounter`, `admission_source`, `admission_type`, `discharge_disposition`, `patient` tables) covering: total record counts, admission-type frequency, top discharge dispositions, missing/anomalous values, age range and distribution, admission-source trends, and average length-of-stay/readmission-rate by admission type and discharge disposition.

In parallel, ran a Python EDA pass on the flat CSV with pandas/matplotlib: age and gender distribution, length-of-stay histogram, a box plot of lab procedures (median ~40, most patients between 30-50), medication-usage bar charts (insulin, metformin, glipizide, glyburide, pioglitazone), a readmission proportion pie chart, race distribution, and readmission patterns across the top 10 medical specialties (over half of `medical_specialty` values were missing/`?`, with Emergency/Trauma the most common known specialty).

Correlation analysis identified the three numeric features most associated with readmission: `number_inpatient` (r = 0.234), `number_diagnoses` (r = 0.105), `number_emergency` (r = 0.103) — these became the feature set for the first modeling pass.

### 2. Regression

Fit Linear Regression, Decision Tree, Gradient Boosting, and XGBoost regressors on the top 3 correlated features against the encoded `readmitted` target, to explore whether the relationship was linear or whether tree-based models captured it better. Scatter plots with regression lines showed weak but visible upward trends (more visits/diagnoses → higher likelihood of readmission). A full MAE/MSE comparison table was scaffolded but not finalized with real output in the working notebook, so no comparison numbers are reported here — this stayed at the exploratory stage rather than reaching a verified best-regression-model conclusion.

### 3. Classification

**Baseline pass** (3 correlated features, stratified 80/20 split: 81,412 train / 20,354 test) — Logistic Regression, Random Forest, and a GridSearchCV-tuned K-Nearest Neighbors (best params: `n_neighbors=9`, `weights=distance`, `metric=euclidean`):

| Model | Accuracy | Macro F1 | Weighted F1 | Recall on `<30` (minority class) |
|---|---|---|---|---|
| Logistic Regression | 0.57 | 0.34 | 0.48 | 0.01 |
| Random Forest | 0.57 | 0.35 | 0.50 | 0.02 |
| K-Nearest Neighbors | 0.51 | 0.37 | 0.49 | 0.06 |

The headline accuracy numbers (~0.51-0.57) look reasonable until you look at the per-class breakdown: every model is essentially predicting the majority `NO` class (recall 0.70-0.91 on `NO`) and almost never catches the `<30`-day readmission class — the one that matters most clinically, since it's the group hospitals would actually want to flag early. This class imbalance, not raw accuracy, is the real finding of the baseline pass.

**Feature-engineered + tuned pass** — added engineered features (`visit_count`, row-wise mean/std of numeric columns and their normalized versions), used Random Forest feature importances for selection (top feature: `visit_count`, importance 0.126), then tuned a Gradient Boosting Classifier via `GridSearchCV` + nested cross-validation (best params: `n_estimators=50`, `learning_rate=0.1`, `max_depth=3`; mean nested CV accuracy ≈ 0.68). Final three-way comparison on held-out test data:

| Model | Accuracy | F1-score |
|---|---|---|
| Logistic Regression | 0.662 | 0.613 |
| Random Forest | 0.632 | 0.616 |
| **Gradient Boosting** | **0.673** | **0.638** |

Gradient Boosting was the best classifier overall, and feature engineering + tuning lifted accuracy from the ~0.51-0.57 baseline to ~0.67. The minority-class recall problem persisted even in the tuned model, though (`<30` recall was still only 0.01 in the final classification report) — flagged as a real limitation rather than glossed over.

### 4. Clustering

**Baseline pass** (`number_inpatient`, `number_diagnoses`, `time_in_hospital`, IQR outlier removal, `StandardScaler`, optimal k=3 via the Elbow Method, PCA for 2D/3D visualization):

| Method | Silhouette Score |
|---|---|
| K-Means | 0.34 |
| Hierarchical (Ward linkage) | 0.40 |
| DBSCAN | 0.15 |

Hierarchical Clustering produced the best-defined clusters in this pass.

**Feature-engineered pass** — re-ran K-Means on the engineered/selected feature set used for the tuned classifier: silhouette improved to 0.49 (Calinski-Harabasz 8,539.5). This wasn't re-compared against Hierarchical/DBSCAN on the same engineered features, so it's reported as a separate, improved result rather than a like-for-like "final winner."

### 5. Mathematics for Machine Learning

Three supporting notebooks implementing the underlying math from scratch in NumPy: an algebraic-operations example, Linear Regression implemented from scratch, and Logistic Regression implemented from scratch — plus a bonus house-price-prediction notebook applying the algebraic concepts to a regression problem.

## Limitations

- Class imbalance in the `readmitted` target was identified but not corrected (e.g. via SMOTE, which was tried once early on but not carried through to the final models) — every classifier struggles to recall the clinically important `<30`-day class.
- The regression task stayed exploratory; no finalized, verified MAE/MSE comparison across the four regression models.
- The two clustering passes used different feature sets and weren't reconciled into one directly comparable "best" result.
- SQL EDA was run against a separate normalized schema rather than feeding directly into the Python modeling pipeline.

## Future Work

Address class imbalance directly (SMOTE/class weighting carried through to the final models, or a recall-focused threshold/metric for the `<30` class specifically); finish a proper regression model comparison; re-run all three clustering methods on the same engineered feature set for a fair comparison; connect the SQL-derived relational insights more directly to feature engineering for the ML models.

## Repository Structure

```
.
├── README.md
├── creative_brief_notebook.ipynb        # SQL+Python EDA, regression, classification, clustering, feature engineering, hyperparameter tuning
├── final_report.pdf                     # business case, methodology, results, conclusion
├── presentation_slides.pdf              # results summary deck
├── data/
│   ├── diabetic_data.csv                # UCI dataset, 101,766 encounters
│   └── IDS_mapping.csv                  # ID-to-description lookup tables
└── math_for_ml/
    ├── algebraic_example.ipynb
    ├── linear_regression_from_scratch.ipynb
    ├── logistic_regression_from_scratch.ipynb
    └── house_price_prediction.ipynb
```

> The dataset is public and de-identified (no real patient-identifying information), so `diabetic_data.csv` (19MB) and `IDS_mapping.csv` are included directly rather than linked externally.

## Tech Stack

`pandas` / `NumPy` · `scikit-learn` (Linear Regression, Decision Tree, Gradient Boosting, Logistic Regression, Random Forest, KNN, K-Means, Agglomerative Clustering, DBSCAN, PCA, GridSearchCV) · `XGBoost` · `imbalanced-learn` (SMOTE) · `joblib` · `matplotlib` / `seaborn` / `plotly` · SQL (PostgreSQL via DBeaver/pgAdmin)

## Skills Demonstrated

End-to-end exploratory data analysis combining SQL (relational schema) and Python (pandas/matplotlib) on a real-world healthcare dataset; regression, classification, and clustering implementation and evaluation; feature engineering and feature selection via Random Forest importances; hyperparameter tuning with GridSearchCV and nested cross-validation; honest diagnosis of class imbalance and its real-world implications rather than reporting accuracy alone; from-scratch NumPy implementation of linear and logistic regression for mathematical fundamentals.

## Acknowledgments

Conducted as an individual deliverable for the "Creative Brief / DataLab" module (Block B, Year 1) at Breda University of Applied Sciences. Dataset: Strack, B., DeShazo, J.P., Gennings, C., et al. (2014), via the UCI Machine Learning Repository.
