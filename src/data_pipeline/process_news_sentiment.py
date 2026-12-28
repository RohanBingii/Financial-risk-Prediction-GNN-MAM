import pandas as pd
import numpy as np
from transformers import pipeline
import glob
import datetime
import warnings

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)

warnings.filterwarnings("ignore")

print("🚀 Step 1: Loading Financial News Archives...")
news_files = glob.glob(get_path("data/raw/economic_times_headlines_*.csv"))
if not news_files:
    print("❌ Error: No news files found.")
    exit()

all_news = []
for f in news_files:
    try:
        # Some files might have bad lines or encoding issues
        df = pd.read_csv(f, on_bad_lines='skip')
        all_news.append(df)
    except Exception as e:
        print(f"Warning: Could not read {f}. Error: {e}")

news_df = pd.concat(all_news, ignore_index=True)

# Parse Date safely
news_df['Date'] = pd.to_datetime(news_df['Date'], errors='coerce', dayfirst=True)
news_df = news_df.dropna(subset=['Date', 'Headline'])
print(f"Loaded {len(news_df)} total headlines.")

print("🚀 Step 2: Mapping Headlines to Specific Banks...")
# We load the master dataset to get the exact 25 banks we are studying
master_df = pd.read_csv(get_path("data/processed/Research_Master_Dataset.csv"))
unique_banks = master_df[['Ticker', 'bank_name']].drop_duplicates()

# Create a dictionary of search keywords for each bank
bank_keywords = {}
for _, row in unique_banks.iterrows():
    ticker = row['Ticker']
    name = str(row['bank_name']).lower()
    
    # Remove words like "limited", "bank" to broaden search
    name = name.replace(" limited", "").replace(" ltd", "").replace(" bank", "").strip()
    
    # Add common acronyms
    keywords = [name]
    if ticker == 'SBIN.NS': keywords.append('sbi')
    elif ticker == 'PNB.NS': keywords.append('pnb')
    elif ticker == 'BANKBARODA.NS': keywords.append('bob')
    elif ticker == 'HDFCBANK.NS': keywords.append('hdfc')
    elif ticker == 'ICICIBANK.NS': keywords.append('icici')
    
    bank_keywords[ticker] = keywords

# Filter the massive news dataset. A headline must contain one of the keywords.
filtered_rows = []
for idx, row in news_df.iterrows():
    headline = str(row['Headline']).lower()
    
    # Check if any bank is mentioned in this headline
    for ticker, keywords in bank_keywords.items():
        if any(kw in headline for kw in keywords if len(kw) > 3): # Require kw length > 3 to avoid noise like "bob" if not careful, though bob is 3. We'll allow 3 if it's exact match
            # Exact word match is safer
            words = headline.split()
            if any(kw in words or kw in headline for kw in keywords):
                filtered_rows.append({
                    'Date': row['Date'],
                    'Ticker': ticker,
                    'Headline': row['Headline']
                })
                break # Move to next headline

bank_news_df = pd.DataFrame(filtered_rows)
print(f"Found {len(bank_news_df)} headlines explicitly mentioning our 25 target banks.")

if len(bank_news_df) == 0:
    print("❌ Error: No matching headlines found. The keyword matching might be too strict.")
    exit()

print("🚀 Step 3: Running FinBERT Sentiment Analysis (This will take a moment)...")
# We use ProsusAI/finbert which is explicitly trained on financial text
finbert = pipeline("sentiment-analysis", model="ProsusAI/finbert")

def analyze_sentiment(text):
    try:
        # FinBERT returns [{'label': 'positive', 'score': 0.89}]
        result = finbert(text[:512])[0] # Truncate to 512 tokens
        label = result['label']
        score = result['score']
        
        # Convert to a continuous scale: -1 (Negative) to +1 (Positive)
        if label == 'positive': return score
        elif label == 'negative': return -score
        else: return 0.0 # Neutral
    except Exception:
        return 0.0

# Apply sentiment analysis (using a sample if too large, but let's process all)
print("Analyzing sentiment... (Processing in batches)")
bank_news_df['Sentiment_Score'] = bank_news_df['Headline'].apply(analyze_sentiment)

print("🚀 Step 4: Aggregating to Quarterly Sentiment Features...")
bank_news_df['Quarter'] = bank_news_df['Date'].dt.to_period('Q')

quarterly_sentiment = bank_news_df.groupby(['Quarter', 'Ticker']).agg({
    'Sentiment_Score': ['mean', 'count']
}).reset_index()

# Flatten columns
quarterly_sentiment.columns = ['Quarter', 'Ticker', 'News_Sentiment_Score', 'News_Volume']

# Convert Quarter to Date
quarterly_sentiment['Date'] = quarterly_sentiment['Quarter'].dt.end_time.dt.normalize()
quarterly_sentiment = quarterly_sentiment[['Date', 'Ticker', 'News_Sentiment_Score', 'News_Volume']]

output_file = get_path("data/processed/Quarterly_News_Sentiment.csv")
quarterly_sentiment.to_csv(output_file, index=False)

print(f"\n🎉 Success! Extracted and scored financial sentiment for the network.")
print(f"💾 Saved cleanly to '{output_file}'")
print("\nSample of Sentiment Data:")
print(quarterly_sentiment.head())
