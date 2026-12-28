import yfinance as yf
import pandas as pd
import datetime

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)


print("🚀 Step 1: Defining the Financial Universe...")

# The Market Benchmark (required to calculate Marginal Expected Shortfall / Systemic Risk)
# ^NSEI is Nifty 50, ^NSEBANK is Nifty Bank. We use Bank Nifty as the financial sector benchmark.
market_index = ["^NSEBANK"]

# Public Sector Banks
psu_banks = [
    "SBIN.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "UNIONBANK.NS", 
    "INDIANB.NS", "IOB.NS", "UCOBANK.NS", "CENTRALBK.NS", "MAHABANK.NS", 
    "BANKINDIA.NS", "PSB.NS"
]

# Private Sector Banks
private_banks = [
    "HDFCBANK.NS", "ICICIBANK.NS", "AXISBANK.NS", "KOTAKBANK.NS", "INDUSINDBK.NS", 
    "YESBANK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS", "BANDHANBNK.NS", "RBLBANK.NS", 
    "CUB.NS", "KARURVYSYA.NS", "SOUTHBANK.NS"
]

# Major NBFCs (Shadow Banks - Crucial for contagion modeling!)
nbfcs = [
    "BAJFINANCE.NS", "BAJAJFINSV.NS", "CHOLAFIN.NS", "SHRIRAMFIN.NS", "MUTHOOTFIN.NS", 
    "MANAPPURAM.NS", "M&MFIN.NS", "RECLTD.NS", "PFC.NS", "LICHSGFIN.NS", 
    "POONAWALLA.NS", "MUTHFIN.NS", "LNTFIN.NS"
]

# Insurance & Asset Management
insurance_amc = [
    "HDFCLIFE.NS", "SBILIFE.NS", "ICICIPRULI.NS", "HDFCAMC.NS", "NAM-INDIA.NS", "GICRE.NS"
]

# Combine all tickers
all_tickers = market_index + psu_banks + private_banks + nbfcs + insurance_amc

# Remove duplicates just in case
all_tickers = list(set(all_tickers))
print(f"Total Institutions + Indices to fetch: {len(all_tickers)}")

# Set date range (Last 5 years is standard for this type of research)
end_date = datetime.date.today()
start_date = end_date - datetime.timedelta(days=5 * 365) # 5 years back

print(f"🚀 Step 2: Downloading Daily Stock Data from {start_date} to {end_date}...")

# Download data. group_by='ticker' structures it perfectly for our needs.
data = yf.download(all_tickers, start=start_date, end=end_date, group_by='ticker', threads=True)

# 🚀 Step 3: Reshaping Data into a clean, research-ready format
print("🚀 Step 3: Reshaping data into a Long-Format DataFrame...")

# yfinance returns a MultiIndex column dataframe. We will flatten it to a 'Long' format:
# [Date, Ticker, Open, High, Low, Close, Adj Close, Volume]
long_data_frames = []

for ticker in all_tickers:
    if ticker in data.columns.levels[0]:
        # Extract data for just this ticker
        ticker_df = data[ticker].copy()
        
        # Drop rows where the market was closed (NaN in Close price)
        ticker_df = ticker_df.dropna(subset=['Close'])
        
        if len(ticker_df) > 0:
            ticker_df['Ticker'] = ticker
            # Reset index to make 'Date' a column
            ticker_df = ticker_df.reset_index()
            long_data_frames.append(ticker_df)
        else:
            print(f"⚠️ Warning: No valid data found for {ticker}")

# Combine all individual ticker dataframes into one massive dataset
master_market_df = pd.concat(long_data_frames, ignore_index=True)

# Sort chronologically and by Ticker
master_market_df = master_market_df.sort_values(by=['Date', 'Ticker']).reset_index(drop=True)

# Save to CSV
output_filename = get_path("data/processed/Comprehensive_Market_Data.csv")
master_market_df.to_csv(output_filename, index=False)

print(f"\n🎉 Success! Downloaded {len(master_market_df)} total daily records.")
print(f"💾 Saved cleanly to '{output_filename}'")
print(f"Next step: We will use this file to calculate Marginal Expected Shortfall (MES)!")
