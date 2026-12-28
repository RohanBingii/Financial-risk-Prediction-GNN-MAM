"""
update_data_for_forecast.py
────────────────────────────────────────────────────────────────
PURPOSE:
  Refreshes the stock market data (Comprehensive_Market_Data.csv) and
  macro data (Quarterly_Macro_Data.csv) to include the most recent
  quarters (e.g., Q4 2025 and Q1 2026) needed for forecasting.

  Run this before prepare_forecast_features.py.

USAGE:
  python3 src/data_pipeline/update_data_for_forecast.py
"""

import yfinance as yf
import pandas as pd
import datetime
import os
import warnings
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)

# ─── 1. Refresh Market Data ───────────────────────────────────────────────────
print("🚀 Step 1: Refreshing daily stock market data...")

psu_banks = [
    "SBIN.NS", "PNB.NS", "BANKBARODA.NS", "CANBK.NS", "UNIONBANK.NS",
    "INDIANB.NS", "IOB.NS", "UCOBANK.NS", "CENTRALBK.NS", "MAHABANK.NS",
    "BANKINDIA.NS", "PSB.NS"
]
private_banks = [
    "HDFCBANK.NS", "ICICIBANK.NS", "AXISBANK.NS", "KOTAKBANK.NS", "INDUSINDBK.NS",
    "YESBANK.NS", "FEDERALBNK.NS", "IDFCFIRSTB.NS", "BANDHANBNK.NS", "RBLBANK.NS",
    "CUB.NS", "KARURVYSYA.NS", "SOUTHBANK.NS"
]
market_index = ["^NSEBANK"]

all_tickers = list(set(market_index + psu_banks + private_banks))

# Extend end_date to today so we capture all available quarters
end_date   = datetime.date.today()
start_date = end_date - datetime.timedelta(days=5 * 365)  # 5 years back

print(f"   Downloading data from {start_date} to {end_date} for {len(all_tickers)} tickers...")
data = yf.download(all_tickers, start=start_date, end=end_date, group_by='ticker', threads=True, progress=False)

long_frames = []
for ticker in all_tickers:
    try:
        ticker_df = data[ticker].copy().dropna(subset=['Close'])
        if len(ticker_df) > 0:
            ticker_df['Ticker'] = ticker
            ticker_df = ticker_df.reset_index()
            long_frames.append(ticker_df)
    except Exception:
        pass

market_df = pd.concat(long_frames, ignore_index=True)
market_df = market_df.sort_values(['Date', 'Ticker']).reset_index(drop=True)

out_market = get_path("data/processed/Comprehensive_Market_Data.csv")
market_df.to_csv(out_market, index=False)
print(f"   ✅ Market data refreshed. {len(market_df)} daily records saved to '{out_market}'")

# ─── 2. Refresh Macro Data ────────────────────────────────────────────────────
print("\n🚀 Step 2: Refreshing macroeconomic data (USD/INR, VIX, NIFTY50)...")
try:
    macro_tickers = {
        "USDINR=X":   "USD_INR",
        "^INDIAVIX":  "INDIA_VIX",
        "^NSEI":      "NIFTY_50"
    }

    macro_frames = {}
    for yt, col_name in macro_tickers.items():
        df = yf.download(yt, start=start_date, end=end_date, progress=False)
        macro_frames[col_name] = df['Close'].rename(col_name)

    macro_df = pd.DataFrame(macro_frames).dropna()
    macro_df.index = pd.to_datetime(macro_df.index)
    macro_df['NIFTY_50_Growth'] = macro_df['NIFTY_50'].pct_change()
    macro_df = macro_df.drop(columns=['NIFTY_50'])

    # Resample to quarterly (quarter-end)
    macro_q = macro_df.resample('QE').mean()
    macro_q.index.name = 'Date'
    macro_q = macro_q.reset_index()
    macro_q['Date'] = macro_q['Date'].dt.strftime('%Y-%m-%d')

    out_macro = get_path("data/processed/Quarterly_Macro_Data.csv")
    macro_q.to_csv(out_macro, index=False)
    print(f"   ✅ Macro data refreshed. {len(macro_q)} quarters saved to '{out_macro}'")

except Exception as e:
    print(f"   ⚠️  Warning: Could not refresh macro data: {e}")
    print("   Proceeding with existing macro data.")

print("\n✅ Data refresh complete! Now run: python3 src/data_pipeline/prepare_forecast_features.py")
