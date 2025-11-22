import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def run_eda(raw_path, outdir):
    """Loads data, runs EDA, and saves artifacts."""
    if not os.path.exists(outdir):
        os.makedirs(outdir)

    df = pd.read_csv(raw_path)
    print(f"Loaded raw CSV shape: {df.shape}")

    # 1. Missingness Report
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    missing_report = pd.DataFrame({'MissingCount': missing, 'MissingPct': missing / len(df)})
    missing_report.to_csv(os.path.join(outdir, 'missingness.csv'))
    print(f"Missingness report saved: {os.path.join(outdir, 'missingness.csv')}")

    # 2. Numeric Summary
    numeric_summary = df.describe().transpose()
    numeric_summary.to_csv(os.path.join(outdir, 'numeric_summary.csv'))
    print("Numeric summary saved.")

    # 3. Target Distribution
    plt.figure(figsize=(12, 5))
    sns.histplot(df['SalePrice'], kde=True, bins=50)
    plt.title('SalePrice Distribution')
    plt.savefig(os.path.join(outdir, 'saleprice_distribution.png'))

    plt.figure(figsize=(12, 5))
    sns.boxplot(x=df['SalePrice'])
    plt.title('SalePrice Boxplot')
    plt.savefig(os.path.join(outdir, 'saleprice_boxplot.png'))
    plt.close('all')
    print("Target distribution plots saved.")

    # 4. Correlation Analysis
    corr = df.corr(numeric_only=True)
    corr_target = corr[['SalePrice']].sort_values(by='SalePrice', ascending=False)
    corr_target.to_csv(os.path.join(outdir, 'correlation_with_saleprice.csv'))

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr.nlargest(15, 'SalePrice')[['SalePrice'] + list(corr.nlargest(15, 'SalePrice').index)], annot=True, cmap='viridis')
    plt.title('Top 15 Features Correlated with SalePrice')
    plt.savefig(os.path.join(outdir, 'correlation_heatmap.png'))
    plt.close('all')
    print("Correlation table & plot saved.")

    # 5. Categorical Overview
    cat_summary = df.select_dtypes(include='object').describe().transpose()
    cat_summary.to_csv(os.path.join(outdir, 'categorical_summary.csv'))
    print("Categorical overview saved.")

    print(f"\nEDA finished. Check the reports in: {outdir}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run EDA on the Ames Housing dataset.")
    parser.add_argument('--raw', required=True, help="Path to the raw input CSV (houses.csv).")
    parser.add_argument('--outdir', required=True, help="Directory to save EDA reports.")
    args = parser.parse_args()
    run_eda(args.raw, args.outdir)