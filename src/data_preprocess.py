# src/data_preprocess.py
import argparse
import os
import joblib
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

def build_preprocessor(df, onehot_max_card=10):
    """
    Build a ColumnTransformer preprocessor.
    - numeric: median impute -> StandardScaler
    - categorical: constant impute -> OneHotEncoder(handle_unknown='ignore')
    Returns (preprocessor, num_cols, cat_cols)
    """
    # Identify numeric and categorical columns
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    # Numeric pipeline
    num_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Categorical pipeline (one-hot; handle unknown categories at prediction time)
    # Note: sklearn 1.2+ uses `sparse_output` param, older versions use `sparse`.
    # Here we use `sparse=False` which works in many versions; if you see a deprecation
    # warning, change to OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, num_cols),
            ('cat', cat_pipeline, cat_cols)
        ],
        remainder='drop'
    )

    return preprocessor, num_cols, cat_cols


def main(args):
    # Load raw CSV
    df = pd.read_csv(args.input)
    os.makedirs(args.outdir, exist_ok=True)

    # Basic target-handling: expect column 'SalePrice'
    target_col = 'SalePrice' if 'SalePrice' in df.columns else None
    if target_col is None:
        raise ValueError("Target column 'SalePrice' not found in input CSV. Rename your target or modify script.")

    # Split into features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Build and fit preprocessor
    preprocessor, num_cols, cat_cols = build_preprocessor(X)
    preprocessor.fit(X)
    X_trans = preprocessor.transform(X)

    # Save preprocessor artifact and processed data1
    artifact = {
        'preprocessor': preprocessor,
        'num_cols': num_cols,
        'cat_cols': cat_cols
    }
    joblib.dump(artifact, args.save_preprocessor)

    processed_path = os.path.join(args.outdir, 'train.pkl')
    joblib.dump({'X': X_trans, 'y': y.values}, processed_path)

    print(f"Saved processed data to {processed_path} and preprocessor to {args.save_preprocessor}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Preprocess housing data and save preprocessor + processed dataset.")
    parser.add_argument('--input', required=True, help='Input raw CSV path (must contain SalePrice column)')
    parser.add_argument('--outdir', required=True, help='Output dir for processed data (will be created if missing)')
    parser.add_argument('--save-preprocessor', default='models/preprocessor.joblib', help='Path to save preprocessor artifact')
    args = parser.parse_args()
    main(args)
