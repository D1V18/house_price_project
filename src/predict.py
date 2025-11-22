"""
Load saved pipeline and predict on new CSV rows.

Usage:
python src/predict.py --input data/raw/new_houses.csv --model models/final_pipeline.joblib --output preds.csv
"""
import argparse
import joblib
import pandas as pd

def main(args):
    # Load the all-in-one pipeline
    # This single file contains both the preprocessor and the trained model
    pipeline = joblib.load(args.model)

    # Read the new, unseen data from the input CSV
    df = pd.read_csv(args.input)

    # Use the pipeline to make predictions
    # The pipeline automatically handles preprocessing (scaling, encoding)
    # before feeding the data to the model.
    predictions = pipeline.predict(df)

    # Create a new DataFrame to store the results
    output_df = df.copy()
    output_df['prediction'] = predictions

    # Save the results (original data + new prediction column) to a new CSV
    output_df.to_csv(args.output, index=False)
    print(f"✅ Predictions saved successfully to: {args.output}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Predict house prices on new data.")
    parser.add_argument('--input', required=True, help='Path to the input CSV file with new houses.')
    parser.add_argument('--model', required=True, help='Path to the saved final_pipeline.joblib file.')
    parser.add_argument('--output', required=True, help='Path to save the output CSV file with predictions.')
    args = parser.parse_args()
    main(args)