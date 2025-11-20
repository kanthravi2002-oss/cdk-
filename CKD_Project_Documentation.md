# Chronic Kidney Disease Prediction Project

## 1. Executive Summary
This project delivers a lightweight Chronic Kidney Disease (CKD) screening platform built around three coordinated components:

1. **Data Engineering** (`prepare_ckd_dataset.py`) � cleans and imputes the noisy Kaggle CKD dataset while persisting the filled dataset and imputation statistics for reproducible pipelines.
2. **Model Development** (`train_ckd_model.py`) � trains a logistic regression pipeline on the cleaned data, exporting a `joblib` pickle that embeds preprocessing and achieves ~89% hold-out accuracy.
3. **Interactive Inference** (`app.py`) � exposes the model through a Streamlit web UI, accepts patient metrics, generates risk assessments (�Likely CKD� / �Not CKD�), and visualises feature influence where available.

Together they provide an end-to-end flow from raw CSV to an interactive screening tool that can be extended or retrained as better data arrives.

---

## 2. Repository Layout & Assets
```
ckd_streamlit_app/
+- app.py                       # Streamlit inference app
+- prepare_ckd_dataset.py       # Data cleaning & imputation script
+- train_ckd_model.py           # Model training script
+- kidney_disease.csv           # Raw dataset (copied from user source)
+- kidney_disease_clean.csv     # Cleaned + imputed dataset
+- imputation_values.json       # Median/mode filling values used across pipeline
+- ckd_model.pkl                # Trained logistic regression pipeline
```

Optional artefacts (e.g., notebooks, additional models) can be added into this folder; the app expects only the `.pkl` file at runtime.

---

## 3. Data Engineering Workflow
### 3.1 Raw Data Challenges
- `kidney_disease.csv` contains 400 rows � 26 columns with widespread missing values (e.g., `rbc`, `pot`, `wc`).
- Categorical values include stray tabs and inconsistent casing (`\tyes`, `\tno`, `ckd\t`).
- Numeric labs are sometimes stored as strings, requiring coercion.

### 3.2 Cleaning & Imputation (`prepare_ckd_dataset.py`)
1. **Standardisation** � lowercases all object columns, strips whitespace, and converts empty strings to `NA`.
2. **Token Normalisation** � maps tabbed tokens and alternate spellings back to canonical labels (e.g., `\tyes ? yes`).
3. **Numeric Coercion** � forces listed numeric columns (`age`, `bp`, `sg`, `al`, etc.) to floats, producing `NaN` when parsing fails.
4. **Imputation Values** � calculates column-wise medians (numeric) and modes (categorical), persisting them in `imputation_values.json` for downstream pipelines.
5. **Filled Dataset** � produces `kidney_disease_clean.csv` where `NaN` values are replaced with the computed statistics.

> Re-run this script whenever the raw dataset changes so the model and app stay consistent.

---

## 4. Model Training & Export
### 4.1 Feature Selection (current baseline)
- Numerical: age, blood pressure, blood sugar (`bgr`), serum creatinine (`sc`), hemoglobin.
- Binary categorical: hypertension (`htn`), diabetes (`dm`).
- Target: `classification` (mapped to `ckd` ? 1, `notckd` ? 0).

### 4.2 Pipeline (`train_ckd_model.py`)
1. Loads `kidney_disease_clean.csv`, filters to valid targets, and remaps yes/no to 1/0.
2. ColumnTransformer standardises numeric features via `StandardScaler` and passes binary indicators through unchanged.
3. Logistic Regression (balanced class weights, 500 max iterations, seeded split with `train_test_split`) learns the CKD boundary.
4. After training, prints a hold-out classification report (precision/recall for CKD and non-CKD) and serialises the entire pipeline�including preprocessing�to `ckd_model.pkl` using `joblib.dump`.

> Because preprocessing lives inside the pipeline, the Streamlit app can feed raw-form inputs directly; no separate scaling code is needed.

### 4.3 Retraining Checklist
- Update `kidney_disease.csv` ? run `python prepare_ckd_dataset.py` ? verify `imputation_values.json`/`kidney_disease_clean.csv` regenerate.
- Train new model via `python train_ckd_model.py` ? confirm metrics ? copy the refreshed `ckd_model.pkl` into production.
- (Optional) extend `REQUIRED_COLUMNS` if you add features; update `app.py` to capture new inputs.

---

## 5. Streamlit Application (`app.py`)
### 5.1 Loading & Validation
- Uses `st.cache_resource` to load `ckd_model.pkl`. Errors surface clearly when the file is missing or corrupted.
- Implements alias mapping (`ALIAS_TO_KEY`) to translate possible model feature names to form inputs (e.g., `bgr` ? `blood_sugar`).

### 5.2 User Interface
- Numeric inputs: age, blood pressure, blood sugar, serum creatinine, hemoglobin (with sensible bounds and defaults).
- Categorical toggles: hypertension and diabetes (Yes/No select boxes ? 1/0).
- Form submission wraps inputs into a pandas `DataFrame` matching the model�s expected column order.

### 5.3 Prediction Flow
1. `model.predict` yields the class label; helper `is_positive_prediction` interprets numbers or strings.
2. `positive_probability` checks for `predict_proba` and extracts the CKD probability, supporting multiple encodings of the positive class.
3. UI messaging: `st.error` for �Likely CKD� (with confidence), `st.success` for �Not CKD�.
4. An expander shows the exact inputs that were scored to aid auditability.
5. Feature importance chart: uses `feature_importances_` for tree models or absolute `coef_` for linear models; falls back gracefully when not available.

### 5.4 Extensibility Points
- Add new fields by extending `NUMERIC_FIELDS`, `CATEGORICAL_FIELDS`, and updating training columns.
- Replace the logistic regression pickle with any scikit-learn model exposing the same feature names.
- Integrate `imputation_values.json` in-app if you later accept CSV uploads or want consistent filling for missing inputs.

---

## 6. End-to-End Execution Guide
1. **Prerequisites** � Python environment with `streamlit`, `pandas`, `scikit-learn`, `numpy`, `joblib`.
2. **Data Prep** � `python prepare_ckd_dataset.py` (regenerates cleaned data and imputation stats).
3. **Model Training** � `python train_ckd_model.py` (creates `ckd_model.pkl`).
4. **Run App** � `streamlit run app.py` (defaults to `http://localhost:8501`).
5. **Sanity Tests** � Try low-risk inputs (e.g., age 45, creatinine 1.2, hemoglobin 13.5 ? �Not CKD�) and high-risk inputs (age 65, creatinine 7.5, hemoglobin 9.0 ? �Likely CKD�); inspect the feature bar chart.

---

## 7. Maintenance & Future Enhancements
- **Data Quality** � Monitor for outliers or schema drift. Update `NORMALISATION_MAP` if new categorical variants appear.
- **Model Monitoring** � Periodically review hold-out metrics. Consider cross-validation, alternative algorithms (XGBoost, RandomForest), and calibration.
- **Explainability** � Integrate SHAP/Lime when richer explanations are required beyond feature importance.
- **Deployment Options** � The Streamlit app can be containerised (Docker) or hosted on Streamlit Cloud; ensure `ckd_model.pkl` ships with the deployment.
- **Security & Privacy** � If using patient data, enforce encryption, authentication, and audit logging before internet exposure.

---

## 8. Key Files & Responsibilities
- `app.py` � UI/serving layer (Streamlit)
- `prepare_ckd_dataset.py` � deterministic data-cleaning transforms
- `train_ckd_model.py` � modelling pipeline with embedded preprocessing
- `kidney_disease.csv` � raw ingest (source of truth)
- `kidney_disease_clean.csv` & `imputation_values.json` � reproducible intermediate artefacts
- `ckd_model.pkl` � deployable inference asset

Maintaining cohesion between these artefacts ensures clinicians and analysts get consistent CKD risk scores with transparent provenance.
