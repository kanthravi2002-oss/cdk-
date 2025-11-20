"""Prepare CKD dataset by cleaning labels and computing imputation values."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).parent
RAW_DATA_PATH = BASE_DIR / 'kidney_disease.csv'
CLEAN_DATA_PATH = BASE_DIR / 'kidney_disease_clean.csv'
IMPUTATION_PATH = BASE_DIR / 'imputation_values.json'

# Columns expected to be numeric after coercion from strings; aligns with Kaggle CKD dataset
NUMERIC_COLUMNS = [
    'age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wc', 'rc'
]

CATEGORICAL_COLUMNS = [
    'rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane'
]

if not RAW_DATA_PATH.exists():
    raise FileNotFoundError(f'Cannot locate {RAW_DATA_PATH}')

# Load raw data
frame = pd.read_csv(RAW_DATA_PATH)

# Standardise string columns by trimming whitespace and lowercasing
for column in frame.select_dtypes(include='object').columns:
    frame[column] = frame[column].astype(str).str.strip().str.lower()
    frame.loc[frame[column].isin({'', 'nan'}), column] = pd.NA

# Normalise categorical tokens that appear with stray tabs or alternate spellings
NORMALISATION_MAP = {
    '\tyes': 'yes',
    '\tno': 'no',
    '\t?': pd.NA,
    'present': 'present',
    'notpresent': 'notpresent',
    'abnormal': 'abnormal',
    'normal': 'normal',
    'good': 'good',
    'poor': 'poor',
}
for column in CATEGORICAL_COLUMNS + ['classification']:
    if column in frame.columns:
        frame[column] = frame[column].map(lambda value: NORMALISATION_MAP.get(value, value) if pd.notna(value) else value)

# Coerce numeric columns
for column in NUMERIC_COLUMNS:
    if column in frame.columns:
        frame[column] = pd.to_numeric(frame[column], errors='coerce')

# Harmonise target labels
if 'classification' in frame.columns:
    frame['classification'] = frame['classification'].replace({'ckd': 'ckd', 'notckd': 'notckd'})
    frame.loc[frame['classification'].isin({'ckd\t', 'ckd\t\t'}), 'classification'] = 'ckd'
    frame.loc[frame['classification'].isin({'notckd\t', 'notckd\t\t'}), 'classification'] = 'notckd'

# Compute imputation values
imputation_values = {'numeric': {}, 'categorical': {}}
for column in NUMERIC_COLUMNS:
    if column in frame.columns:
        median_value = float(frame[column].median(skipna=True))
        imputation_values['numeric'][column] = median_value

for column in CATEGORICAL_COLUMNS:
    if column in frame.columns:
        modes = frame[column].mode(dropna=True)
        imputation_values['categorical'][column] = modes.iloc[0] if not modes.empty else None

# Apply imputation to create a cleaned copy
clean_frame = frame.copy()
for column, value in imputation_values['numeric'].items():
    clean_frame[column] = clean_frame[column].fillna(value)

for column, value in imputation_values['categorical'].items():
    if value is not None:
        clean_frame[column] = clean_frame[column].fillna(value)

# Persist outputs
clean_frame.to_csv(CLEAN_DATA_PATH, index=False)
with open(IMPUTATION_PATH, 'w', encoding='utf-8') as handle:
    json.dump(imputation_values, handle, indent=2)

print(f'Saved cleaned dataset to {CLEAN_DATA_PATH.name} with shape {clean_frame.shape}.')
print(f'Saved imputation values to {IMPUTATION_PATH.name}.')
"""
Note: Downstream training scripts should reuse these imputation values so
predictions remain consistent with the Streamlit app.
"""
