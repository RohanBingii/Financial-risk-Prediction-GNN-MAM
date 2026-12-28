import pandas as pd
import numpy as np
import torch
from statsmodels.tsa.stattools import grangercausalitytests
from torch_geometric.data import Data
import warnings
warnings.filterwarnings("ignore")

print("🚀 Step 1: Loading Master Dataset and Market Data...")
try:
    master_df = pd.read_csv(get_path("data/processed/Research_Master_Dataset.csv"))
    master_df['Date'] = pd.to_datetime(master_df['Date'])
    
    market_df = pd.read_csv(get_path("data/processed/Comprehensive_Market_Data.csv"))
    market_df['Date'] = pd.to_datetime(market_df['Date'])
except FileNotFoundError:
    print("❌ Error: Missing datasets. Run data pipelines first.")
    exit()

unique_dates = sorted(master_df['Date'].unique())
unique_tickers = sorted(master_df['Ticker'].unique())

print(f"Dataset covers {len(unique_dates)} quarters and {len(unique_tickers)} banks.")

# Identify Feature Columns (Everything except metadata and labels)
exclude_cols = ['Ticker', 'Date', 'bank_name', 'bank_type', 'Is_Risky']
feature_cols = [c for c in master_df.columns if c not in exclude_cols]

# Scale features globally so the GNN learns a uniform representation
from sklearn.preprocessing import StandardScaler

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)

scaler = StandardScaler()
master_df[feature_cols] = scaler.fit_transform(master_df[feature_cols])

print("🚀 Step 2: Constructing Dynamic Empirical Networks (Granger Causality)...")

temporal_graphs = []

for quarter_end in unique_dates:
    quarter_fundamentals = master_df[master_df['Date'] == quarter_end].copy()
    quarter_fundamentals = quarter_fundamentals.sort_values('Ticker').reset_index(drop=True)
    
    # 1. Node Features (X)
    x = torch.tensor(quarter_fundamentals[feature_cols].values, dtype=torch.float)
    
    # 2. Labels (Y)
    y = torch.tensor(quarter_fundamentals['Is_Risky'].values, dtype=torch.float)
    
    # 3. Graph Edges (A -> B means A granger-causes B)
    # We look at the past 90 days of daily returns leading up to the quarter_end
    start_date = quarter_end - pd.Timedelta(days=90)
    
    quarter_market = market_df[(market_df['Date'] > start_date) & (market_df['Date'] <= quarter_end)].copy()
    
    # Pivot so columns are Tickers and rows are Dates containing Daily Returns
    quarter_market['Daily_Return'] = quarter_market.groupby('Ticker')['Close'].pct_change()
    returns_pivot = quarter_market.pivot(index='Date', columns='Ticker', values='Daily_Return').dropna()
    
    edge_indices = []
    edge_weights = []
    
    num_nodes = len(unique_tickers)
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                ticker_i = unique_tickers[i]
                ticker_j = unique_tickers[j]
                
                # Check if we have enough return data for this pair
                if ticker_i in returns_pivot.columns and ticker_j in returns_pivot.columns:
                    data_pair = returns_pivot[[ticker_j, ticker_i]] # [Target, Predictor]
                    if len(data_pair) > 30: # Need enough days for a statistical test
                        try:
                            # Test if i granger-causes j (maxlag=2 days)
                            gc_res = grangercausalitytests(data_pair, maxlag=[2], verbose=False)
                            p_value = gc_res[2][0]['ssr_ftest'][1] # Get p-value of F-test
                            
                            if p_value < 0.05: # Statistically significant contagion!
                                edge_indices.append([i, j])
                                # Weight is inversely proportional to p-value (lower p = stronger signal)
                                weight = 1.0 - p_value
                                edge_weights.append(weight)
                        except Exception:
                            pass # Collinear data or singular matrix
                            
    if len(edge_indices) > 0:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float)
        
    graph = Data(x=x, edge_index=edge_index, edge_attr=edge_weight, y=y)
    temporal_graphs.append(graph)

print(f"\n🎉 Success! Built {len(temporal_graphs)} Empirical Temporal Graphs using Granger Causality.")
print("Sample Graph Structure:")
print(temporal_graphs[-1])

output_file = get_path("data/graphs/empirical_temporal_graphs.pt")
torch.save(temporal_graphs, output_file)
print(f"💾 Saved cleanly to '{output_file}'")
