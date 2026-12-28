import pandas as pd
import numpy as np

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)


print("🚀 Step 1: Loading Comprehensive Market Data...")
try:
    df = pd.read_csv(get_path("data/processed/Comprehensive_Market_Data.csv"))
    df['Date'] = pd.to_datetime(df['Date'])
except FileNotFoundError:
    print("❌ Error: 'Comprehensive_Market_Data.csv' not found. Run fetch_comprehensive_market_data.py first.")
    exit()

# Sort data
df = df.sort_values(by=['Ticker', 'Date']).reset_index(drop=True)

# Calculate Daily Returns
print("🚀 Step 2: Calculating Daily Returns...")
df['Daily_Return'] = df.groupby('Ticker')['Close'].pct_change()

# Drop rows with NaN returns (first day of each ticker)
df = df.dropna(subset=['Daily_Return']).copy()

# Add a 'Quarter' column for grouping
df['Quarter'] = df['Date'].dt.to_period('Q')

# Extract Market Index Data (^NSEBANK)
market_df = df[df['Ticker'] == '^NSEBANK'].copy()
market_df = market_df[['Date', 'Quarter', 'Daily_Return']].rename(columns={'Daily_Return': 'Market_Return'})

if len(market_df) == 0:
    print("❌ Error: Market Index '^NSEBANK' not found in dataset.")
    exit()

# Merge market return back into the main dataset
df = pd.merge(df, market_df[['Date', 'Market_Return']], on='Date', how='left')

# Drop the market index from the main dataframe as we only want to calculate MES for banks
df = df[df['Ticker'] != '^NSEBANK'].copy()

print("🚀 Step 3: Calculating Marginal Expected Shortfall (MES) per Quarter...")

def calculate_mes(quarter_data):
    """
    Calculates MES for a single bank in a single quarter.
    MES = Average return of the bank on the 5% worst days of the market.
    """
    # 1. Identify the 5% worst market days in this quarter
    # Note: Market_Return is the same for all rows on a given date, so we just drop duplicates to find thresholds
    unique_market_days = quarter_data.drop_duplicates(subset=['Date'])
    
    # If a quarter has very few trading days (e.g., incomplete current quarter), skip or adjust
    if len(unique_market_days) < 20: 
        return pd.Series({'MES': np.nan})
        
    # Find the 5th percentile of market returns (the threshold for a "crash" day)
    # E.g., if threshold is -0.02, any day worse than -2% is a crisis day
    threshold_5pct = unique_market_days['Market_Return'].quantile(0.05)
    
    # Filter for the crisis days
    crisis_days = quarter_data[quarter_data['Market_Return'] <= threshold_5pct]
    
    # 2. Calculate the average return of the bank on those crisis days
    # We multiply by -1 so that a higher MES means higher risk (greater loss)
    mes = -1 * crisis_days['Daily_Return'].mean()
    
    return pd.Series({'MES': mes, 'Total_Trading_Days': len(unique_market_days)})

# Group by Quarter and Ticker, then apply MES calculation
mes_df = df.groupby(['Quarter', 'Ticker']).apply(calculate_mes).reset_index()
mes_df = mes_df.dropna(subset=['MES'])

print("🚀 Step 4: Generating Ground-Truth Risk Labels...")

def assign_labels(quarter_group):
    """
    Assigns Label=1 to the top 20% most risky banks in a given quarter based on MES.
    """
    # Top 20% threshold
    threshold = quarter_group['MES'].quantile(0.80)
    quarter_group = quarter_group.copy()
    quarter_group['Is_Risky'] = (quarter_group['MES'] >= threshold).astype(int)
    return quarter_group

labeled_groups = []
for name, group in mes_df.groupby('Quarter'):
    labeled_groups.append(assign_labels(group))

labeled_df = pd.concat(labeled_groups).reset_index(drop=True)

# Convert Quarter back to End-of-Quarter Date to match fundamental data format
labeled_df['Date'] = labeled_df['Quarter'].dt.end_time.dt.normalize()

# Select final columns
final_labels = labeled_df[['Ticker', 'Date', 'MES', 'Is_Risky']].sort_values(by=['Date', 'Ticker'])

output_filename = get_path("data/processed/Research_Grade_Risk_Labels.csv")
final_labels.to_csv(output_filename, index=False)

print(f"\n🎉 Success! Generated {len(final_labels)} quarterly risk labels.")
print(f"💾 Saved cleanly to '{output_filename}'")
print("\nSample of generated labels:")
print(final_labels.head(10))
