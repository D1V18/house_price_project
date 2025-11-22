"""
Train baseline (Ridge) and XGBoost models on processed data.
Also, create and save a final pipeline with the best model.

Usage:
python src/train.py --data data/processed/train.pkl --outdir models --preprocessor models/preprocessor.joblib --raw-data-path data/raw/houses.csv
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd  # <-- ADDED: To read raw data for the final pipeline
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline  # <-- ADDED: To create the final pipeline
import xgboost as xgb

def evaluate_model(model, X_val, y_val):
    preds = model.predict(X_val)
    mae = mean_absolute_error(y_val, preds)
    rmse =np.sqrt(mean_squared_error(y_val, preds))  # Uses squared=False for RMSE
    r2 = r2_score(y_val, preds)
    return {'mae': float(mae), 'rmse': float(rmse), 'r2': float(r2)}

def main(args):
    # --- This part is the same: Train and evaluate individual models ---
    data = joblib.load(args.data)
    X = data['X']
    y = data['y']

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    os.makedirs(args.outdir, exist_ok=True)

    # Baseline: Ridge
    ridge = Ridge(random_state=42)
    ridge.fit(X_train, y_train)
    joblib.dump(ridge, os.path.join(args.outdir, 'ridge_baseline.joblib'))
    ridge_metrics = evaluate_model(ridge, X_val, y_val)

    # XGBoost
    xgbr = xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_estimators=200)
    xgbr.fit(X_train, y_train)
    joblib.dump(xgbr, os.path.join(args.outdir, 'xgboost.joblib'))
    xgb_metrics = evaluate_model(xgbr, X_val, y_val)

    print("Ridge metrics:", ridge_metrics)
    print("XGBoost metrics:", xgb_metrics)

    joblib.dump({'ridge': ridge_metrics, 'xgboost': xgb_metrics}, os.path.join(args.outdir, 'metrics_summary.joblib'))

    # --- NEW SECTION: CREATE AND SAVE FINAL DEPLOYMENT PIPELINE ---
    print("\nCreating and saving the final deployment pipeline...")

    # Load the preprocessor that was saved by data_preprocess.py
    preprocessor_artifact = joblib.load(args.preprocessor)
    preprocessor = preprocessor_artifact['preprocessor']

    # Create the final pipeline by chaining the preprocessor and the XGBoost model
    final_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('regressor', xgb.XGBRegressor(objective='reg:squarederror', random_state=42, n_estimators=200))
    ])

    # Load the original, raw data to train the full pipeline from scratch
    full_df = pd.read_csv(args.raw_data_path)
    X_full = full_df.drop(columns=['SalePrice'])
    y_full = full_df['SalePrice']

    # Fit the entire pipeline on the full raw dataset
    final_pipeline.fit(X_full, y_full)

    # Save the final, all-in-one pipeline
    pipeline_path = os.path.join(args.outdir, 'final_pipeline.joblib')
    joblib.dump(final_pipeline, pipeline_path)
    print(f"✅ Final pipeline saved successfully to: {pipeline_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='Path to processed data (train.pkl)')
    parser.add_argument('--outdir', required=True, help='Models output dir')
    # --- ADDED: New arguments needed to build the final pipeline ---
    parser.add_argument('--preprocessor', required=True, help='Path to the saved preprocessor.joblib file')
    parser.add_argument('--raw-data-path', required=True, help='Path to the original raw data CSV file')
    args = parser.parse_args()
    main(args)