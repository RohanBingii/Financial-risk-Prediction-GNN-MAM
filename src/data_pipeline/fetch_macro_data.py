import yfinance as yf
import pandas as pd
import datetime

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)


print("🚀 Step 1: Defining Macroeconomic Indicators...")

# We use proxies available on Yahoo Finance for seamless integration without API keys
macro_tickers = {
    "USD_INR": "INR=X",        # Exchange Rate
    "INDIA_VIX": "^INDIAVIX",  # Market Volatility Index (Fear Gauge)
    "NIFTY_50": "^NSEI"        # Broad Market Economic Health
}

end_date = datetime.date.today()
start_date = end_date - datetime.timedelta(days=5 * 365) # 5 years back

print(f"🚀 Step 2: Downloading Daily Macro Data from {start_date} to {end_date}...")

# Download data
data = yf.download(list(macro_tickers.values()), start=start_date, end=end_date, group_by='ticker')

print("🚀 Step 3: Reshaping and Aggregating to Quarterly Data...")

macro_frames = []

for name, ticker in macro_tickers.items():
    if ticker in data.columns.levels[0]:
        df = data[ticker].copy().dropna(subset=['Close'])
        df = df.reset_index()
        
        # We only need the Date and Close price
        df = df[['Date', 'Close']].rename(columns={'Close': name})
        macro_frames.append(df)

# Merge all macro indicators on Date
if macro_frames:
    master_macro = macro_frames[0]
    for i in range(1, len(macro_frames)):
        master_macro = pd.merge(master_macro, macro_frames[i], on='Date', how='outer')
        
    master_macro = master_macro.sort_values('Date').ffill().bfill() # Forward/backward fill missing days
    
    # Add Quarter column to aggregate
    master_macro['Quarter'] = master_macro['Date'].dt.to_period('Q')
    
    # Calculate Quarterly Macro Features
    # We take the mean of the exchange rate and VIX for the quarter, and the % change for Nifty 50
    quarterly_macro = master_macro.groupby('Quarter').agg({
        'USD_INR': 'mean',
        'INDIA_VIX': 'mean',
        'NIFTY_50': 'last' # Take the last day's closing price
    }).reset_index()
    
    # Calculate Nifty 50 Quarterly Return (Growth)
    quarterly_macro['NIFTY_50_Growth'] = quarterly_macro['NIFTY_50'].pct_change().fillna(0)
    
    # Convert Quarter back to standard End of Quarter Date
    quarterly_macro['Date'] = quarterly_macro['Quarter'].dt.end_time.dt.normalize()
    
    # Final output
    final_macro = quarterly_macro[['Date', 'USD_INR', 'INDIA_VIX', 'NIFTY_50_Growth']]
    
    output_filename = get_path("data/processed/Quarterly_Macro_Data.csv")
    final_macro.to_csv(output_filename, index=False)
    
    print(f"\n🎉 Success! Downloaded and processed Macroeconomic Data.")
    print(f"💾 Saved cleanly to '{output_filename}'")
    print("\nSample of Macro Data:")
    print(final_macro.head())
else:
    print("❌ Error: Could not download macro data.")
