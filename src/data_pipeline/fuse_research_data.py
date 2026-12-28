import pandas as pd
import numpy as np

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)


print("🚀 Step 1: Loading Fundamental Data (25 Banks)...")
fundamentals = pd.read_csv(get_path("data/processed/bank_financial_risk_data.csv"))

# Clean the period column. We only want quarterly data (YYYY-MM-DD format), not yearly summaries (YYYY)
fundamentals = fundamentals[fundamentals['period'].astype(str).str.len() > 4].copy()
fundamentals['Date'] = pd.to_datetime(fundamentals['period'])
fundamentals = fundamentals.drop(columns=['period'])

# Keep only the essential financial features for the GNN (we can't use all 50 or it will overfit)
# We pick a mix of Size, Asset Quality, Capital, and Profitability
key_features = [
    'ticker', 'Date', 'bank_name', 'bank_type',
    'total_assets_global_cr', 'total_borrowings_global_cr', 
    'gross_npa_ratio_pct', 'provision_coverage_ratio_pct',
    'crar_pct', 'tier1_ratio_pct', 'nim_pct', 'roa_pct', 'roe_pct',
    'cost_income_ratio_pct', 'credit_deposit_ratio'
]
fundamentals = fundamentals[key_features].rename(columns={'ticker': 'Ticker'})

print(f"✅ Loaded fundamentals for {fundamentals['Ticker'].nunique()} banks.")

print("🚀 Step 2: Loading Research-Grade Labels (MES)...")
try:
    labels_df = pd.read_csv(get_path("data/processed/Research_Grade_Risk_Labels.csv"))
    labels_df['Date'] = pd.to_datetime(labels_df['Date'])
except FileNotFoundError:
    print("❌ Error: Run calculate_mes_labels.py first.")
    exit()

print("🚀 Step 3: Loading Macroeconomic Data...")
try:
    macro_df = pd.read_csv(get_path("data/processed/Quarterly_Macro_Data.csv"))
    macro_df['Date'] = pd.to_datetime(macro_df['Date'])
except FileNotFoundError:
    print("❌ Error: Run fetch_macro_data.py first.")
    exit()

print("🚀 Step 4: Loading Financial News Sentiment Data...")
try:
    news_df = pd.read_csv(get_path("data/processed/Quarterly_News_Sentiment.csv"))
    news_df['Date'] = pd.to_datetime(news_df['Date'])
except FileNotFoundError:
    print("⚠️ Warning: Quarterly_News_Sentiment.csv not found. Proceeding without news sentiment.")
    news_df = pd.DataFrame(columns=['Date', 'Ticker', 'News_Sentiment_Score', 'News_Volume'])

print("🚀 Step 5: Fusing all data sources into a Master Dataset...")

# Merge Fundamentals with Labels
master_df = pd.merge(fundamentals, labels_df, on=['Ticker', 'Date'], how='inner')

# Merge Macro Data
master_df = pd.merge(master_df, macro_df, on='Date', how='left')

# Merge News Sentiment Data
if not news_df.empty:
    master_df = pd.merge(master_df, news_df, on=['Ticker', 'Date'], how='left')
    # Fill missing sentiment with 0 (neutral) and volume with 0
    master_df['News_Sentiment_Score'] = master_df['News_Sentiment_Score'].fillna(0)
    master_df['News_Volume'] = master_df['News_Volume'].fillna(0)

# Drop any rows with NaN in critical columns
master_df = master_df.dropna()

output_file = get_path("data/processed/Research_Master_Dataset.csv")
master_df.to_csv(output_file, index=False)

print(f"\n🎉 Success! The ultimate research dataset is ready.")
print(f"Total rows: {len(master_df)}")
print(f"Number of distinct banks in final dataset: {master_df['Ticker'].nunique()}")
print(f"💾 Saved cleanly to '{output_file}'")
