"""
prepare_forecast_features.py
────────────────────────────────────────────────────────────────
PURPOSE:
  Appends new quarterly feature rows to the master dataset for
  any quarters that are missing fundamentals data.

  Since the GNN model only needs the FEATURE ROWS (X), not ground-truth
  labels (Y), we can create placeholder rows for future quarters
  using the most recent available fundamental data.

  ⚠️  BEST CASE: You have actual bank fundamentals for the new quarters
      (Q4 2025, Q1 2026) in your bank_financial_risk_data.csv. If so,
      just re-run fuse_research_data.py and this script is not needed.

  FALLBACK: If you don't have new fundamentals yet, this script
            forward-fills the last known fundamental row for each bank
            so the model can still make a forecast.

USAGE:
  python3 src/data_pipeline/prepare_forecast_features.py

  Set TARGET_QUARTERS below to the quarters you want to forecast.
"""

import pandas as pd
import numpy as np
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)

# ─── CONFIGURE: Which quarters do you want to add? ────────────────────────────
# Q4 2025 = 2025-12-31, Q1 2026 = 2026-03-31
TARGET_QUARTERS = ["2025-12-31", "2026-03-31"]
# ──────────────────────────────────────────────────────────────────────────────

master_path = get_path("data/processed/Research_Master_Dataset.csv")
df = pd.read_csv(master_path)
df['Date'] = pd.to_datetime(df['Date'])

print(f"Current dataset: {df['Date'].nunique()} quarters, {df['Ticker'].nunique()} banks")
print(f"Latest quarter : {df['Date'].max().strftime('%Y-%m-%d')}")

# Load updated macro data
macro_path = get_path("data/processed/Quarterly_Macro_Data.csv")
try:
    macro_df = pd.read_csv(macro_path)
    macro_df['Date'] = pd.to_datetime(macro_df['Date'])
    print(f"✅ Loaded macro data up to {macro_df['Date'].max().strftime('%Y-%m-%d')}")
except FileNotFoundError:
    macro_df = None
    print("⚠️  No macro data found, macro columns will be forward-filled.")

# Load updated sentiment data
news_path = get_path("data/processed/Quarterly_News_Sentiment.csv")
try:
    news_df = pd.read_csv(news_path)
    news_df['Date'] = pd.to_datetime(news_df['Date'])
    print(f"✅ Loaded news sentiment up to {news_df['Date'].max().strftime('%Y-%m-%d')}")
except FileNotFoundError:
    news_df = None
    print("⚠️  No news sentiment data found, will use neutral (0).")

added_quarters = []

for q in TARGET_QUARTERS:
    q_date = pd.Timestamp(q)

    if q_date in df['Date'].values:
        print(f"   ℹ️  Quarter {q} already exists in dataset. Skipping.")
        continue

    print(f"\n🚀 Building features for new quarter: {q}")

    # Forward-fill: Take last known fundamental data for each bank
    latest_fundamentals = df[df['Date'] == df['Date'].max()].copy()
    latest_fundamentals['Date'] = q_date

    # Placeholder label (unknown) — will not be used for inference
    latest_fundamentals['Is_Risky'] = -1
    latest_fundamentals['MES'] = np.nan

    # Update macro columns if available
    macro_cols = ['USD_INR', 'INDIA_VIX', 'NIFTY_50_Growth']
    for col in macro_cols:
        if col in latest_fundamentals.columns:
            if macro_df is not None and q_date in macro_df['Date'].values:
                macro_row = macro_df[macro_df['Date'] == q_date]
                if col in macro_row.columns:
                    latest_fundamentals[col] = macro_row[col].values[0]
                    print(f"   ✅ Updated {col} from macro data")

    # Update news sentiment if available
    if 'News_Sentiment_Score' in latest_fundamentals.columns:
        for ticker in latest_fundamentals['Ticker'].unique():
            if news_df is not None:
                news_row = news_df[(news_df['Ticker'] == ticker) & (news_df['Date'] == q_date)]
                if not news_row.empty:
                    latest_fundamentals.loc[latest_fundamentals['Ticker'] == ticker, 'News_Sentiment_Score'] = news_row['News_Sentiment_Score'].values[0]
                    latest_fundamentals.loc[latest_fundamentals['Ticker'] == ticker, 'News_Volume'] = news_row['News_Volume'].values[0]
            else:
                latest_fundamentals.loc[latest_fundamentals['Ticker'] == ticker, 'News_Sentiment_Score'] = 0.0
                latest_fundamentals.loc[latest_fundamentals['Ticker'] == ticker, 'News_Volume'] = 0.0

    df = pd.concat([df, latest_fundamentals], ignore_index=True)
    added_quarters.append(q)
    print(f"   ✅ Added {len(latest_fundamentals)} rows for {q}")

if added_quarters:
    df = df.sort_values(['Date', 'Ticker']).reset_index(drop=True)
    df.to_csv(master_path, index=False)
    print(f"\n✅ Master dataset updated with quarters: {added_quarters}")
    print(f"   New shape: {df.shape[0]} rows × {df.shape[1]} columns")
else:
    print("\nNo new quarters were added.")

print("\nNext step: python3 src/graph_pipeline/build_forecast_graphs.py")
