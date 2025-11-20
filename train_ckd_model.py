"""Train CKD classifier and export Streamlit-compatible pickle."""
from __future__ import annotations

import joblib
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).parent
CLEAN_DATA_PATH = BASE_DIR / 'kidney_disease_clean.csv'
IMPUTATION_PATH = BASE_DIR / 'imputation_values.json'
MODEL_PATH = BASE_DIR / 'ckd_model.pkl'

REQUIRED_COLUMNS = {
    'age': 'age',
    'bp': 'blood_pressure',
    'bgr': 'blood_sugar',
    'sc': 'creatinine',
    'hemo': 'hemoglobin',
    'htn': 'hypertension',
    'dm': 'diabetes',
}
TARGET_COLUMN = 'classification'

if not CLEAN_DATA_PATH.exists():
    raise FileNotFoundError('Run prepare_ckd_dataset.py first to create kidney_disease_clean.csv')

frame = pd.read_csv(CLEAN_DATA_PATH)
if TARGET_COLUMN not in frame.columns:
    raise ValueError('Target column "classification" not found in cleaned dataset.')

# retain only CKD and non-CKD records
frame[TARGET_COLUMN] = frame[TARGET_COLUMN].str.strip().str.lower()
frame = frame[frame[TARGET_COLUMN].isin({'ckd', 'notckd'})].copy()
frame['target'] = frame[TARGET_COLUMN].map({'ckd': 1, 'notckd': 0})

missing_source = [col for col in REQUIRED_COLUMNS if col not in frame.columns]
if missing_source:
    raise ValueError(f'Missing columns in cleaned dataset: {missing_source}')

X = frame[list(REQUIRED_COLUMNS.keys())].rename(columns=REQUIRED_COLUMNS)
X['hypertension'] = X['hypertension'].map({'yes': 1, 'no': 0}).astype(float)
X['diabetes'] = X['diabetes'].map({'yes': 1, 'no': 0}).astype(float)
y = frame['target']

numeric_features = ['age', 'blood_pressure', 'blood_sugar', 'creatinine', 'hemoglobin']
boolean_features = ['hypertension', 'diabetes']

preprocess = ColumnTransformer(
    transformers=[
        ('numeric', StandardScaler(), numeric_features),
        ('identity', 'passthrough', boolean_features),
    ]
)

classifier = LogisticRegression(max_iter=500, class_weight='balanced', random_state=42)

pipeline = Pipeline([
    ('preprocess', preprocess),
    ('model', classifier),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline.fit(X_train, y_train)

predictions = pipeline.predict(X_test)
report = classification_report(y_test, predictions)

joblib.dump(pipeline, MODEL_PATH)

print('Model saved to', MODEL_PATH)
print('\nClassification report on hold-out set:')
print(report)

if IMPUTATION_PATH.exists():
    print('\nReminder: Keep using imputation values from imputation_values.json when preprocessing new data.')
