"""
build_forecast_graphs.py
────────────────────────────────────────────────────────────────
PURPOSE:
  Builds the temporal graph sequence needed for forecasting a
  FUTURE quarter (e.g., Q2 2026 = June 30, 2026).

  The GNN-MAM model looks back SEQ_LEN=4 quarters to predict the
  next one. This script constructs the 4-quarter context window
  for ANY target forecast date and saves it as a .pt file.

USAGE:
  python3 src/graph_pipeline/build_forecast_graphs.py

  Change FORECAST_TARGET_DATE below to adjust which quarter you
  want to predict.

OUTPUT:
  data/graphs/forecast_graphs.pt  ← used by predict_future.py
"""

import pandas as pd
import numpy as np
import torch
from statsmodels.tsa.stattools import grangercausalitytests
from torch_geometric.data import Data
from sklearn.preprocessing import StandardScaler
import warnings
import os
warnings.filterwarnings("ignore")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)

# ─── CONFIGURE: The quarter you want to FORECAST ──────────────────────────────
# This is the quarter whose risk you want to PREDICT.
# The 4 quarters BEFORE this date will be used as the context window.
FORECAST_TARGET_DATE = "2026-06-30"   # ← Change this for different forecasts
SEQ_LEN = 4                            # Number of history quarters (must match train.py)
# ──────────────────────────────────────────────────────────────────────────────

print(f"🎯 Building forecast context for: {FORECAST_TARGET_DATE}")
print(f"   (Uses {SEQ_LEN} preceding quarters as input window)\n")

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
print("🚀 Step 1: Loading master dataset and market data...")
try:
    master_df = pd.read_csv(get_path("data/processed/Research_Master_Dataset.csv"))
    master_df['Date'] = pd.to_datetime(master_df['Date'])
    market_df = pd.read_csv(get_path("data/processed/Comprehensive_Market_Data.csv"))
    market_df['Date'] = pd.to_datetime(market_df['Date'])
except FileNotFoundError as e:
    print(f"❌ Error: {e}")
    print("   Run update_data_for_forecast.py and prepare_forecast_features.py first.")
    exit()

# ─── 2. Identify the 4-quarter window ─────────────────────────────────────────
all_dates = sorted(master_df['Date'].unique())
forecast_date = pd.Timestamp(FORECAST_TARGET_DATE)

# Filter to only dates BEFORE the forecast target
available_dates = [d for d in all_dates if d < forecast_date]

if len(available_dates) < SEQ_LEN:
    print(f"❌ Error: Need at least {SEQ_LEN} quarters before {FORECAST_TARGET_DATE}.")
    print(f"   Only {len(available_dates)} available: {[str(d.date()) for d in available_dates]}")
    exit()

context_dates = available_dates[-SEQ_LEN:]   # Last 4 quarters
print(f"✅ Context window (input to model):")
for i, d in enumerate(context_dates, 1):
    print(f"   T-{SEQ_LEN - i + 1}  {d.strftime('%Y-%m-%d')}")
print(f"   ↓ Predicting: {FORECAST_TARGET_DATE}")

# ─── 3. Build & Scale Features ────────────────────────────────────────────────
print("\n🚀 Step 2: Scaling features using training data distribution...")
unique_tickers = sorted(master_df['Ticker'].unique())

# ⚠️  IMPORTANT: exclude_cols must EXACTLY match build_granger_network.py
# so that the feature count matches what the model was trained with.
exclude_cols = ['Ticker', 'Date', 'bank_name', 'bank_type', 'Is_Risky']
feature_cols = [c for c in master_df.columns if c not in exclude_cols]

print(f"   Feature count: {len(feature_cols)} → {feature_cols}")

# For forward-filled quarters, MES will be NaN — fill with 0 (mean-imputation after scaling)
master_df[feature_cols] = master_df[feature_cols].fillna(0)

# Fit scaler on historical (labelled) data only — no leakage from future quarters
scaler = StandardScaler()
train_data = master_df[master_df['Is_Risky'].isin([0, 1])].copy()
scaler.fit(train_data[feature_cols])
master_df[feature_cols] = scaler.transform(master_df[feature_cols])

# ─── 4. Build Temporal Graphs for the Context Window ──────────────────────────
print("\n🚀 Step 3: Building Granger Causality graphs for each context quarter...")
context_graphs = []

for quarter_end in context_dates:
    qf = master_df[master_df['Date'] == quarter_end].sort_values('Ticker').reset_index(drop=True)

    # Node features
    x = torch.tensor(qf[feature_cols].values, dtype=torch.float)

    # Labels (real or placeholder — model won't use them at inference time)
    y_vals = qf['Is_Risky'].values
    y_vals = np.where(y_vals == -1, 0, y_vals)   # Replace placeholder -1 with 0
    y = torch.tensor(y_vals, dtype=torch.float)

    # Granger causality edges
    start_date = quarter_end - pd.Timedelta(days=90)
    qm = market_df[(market_df['Date'] > start_date) & (market_df['Date'] <= quarter_end)].copy()
    qm['Daily_Return'] = qm.groupby('Ticker')['Close'].pct_change()
    ret_pivot = qm.pivot(index='Date', columns='Ticker', values='Daily_Return').dropna()

    edge_indices, edge_weights = [], []
    num_nodes = len(unique_tickers)
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i == j:
                continue
            ti, tj = unique_tickers[i], unique_tickers[j]
            if ti in ret_pivot.columns and tj in ret_pivot.columns:
                pair = ret_pivot[[tj, ti]]
                if len(pair) > 30:
                    try:
                        gc = grangercausalitytests(pair, maxlag=[2], verbose=False)
                        p  = gc[2][0]['ssr_ftest'][1]
                        if p < 0.05:
                            edge_indices.append([i, j])
                            edge_weights.append(1.0 - p)
                    except Exception:
                        pass

    if edge_indices:
        edge_index  = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float)
    else:
        edge_index  = torch.empty((2, 0), dtype=torch.long)
        edge_weight = torch.empty((0,), dtype=torch.float)

    graph = Data(x=x, edge_index=edge_index, edge_attr=edge_weight, y=y)
    context_graphs.append(graph)
    print(f"   ✅ {quarter_end.strftime('%Y-%m-%d')} — {len(unique_tickers)} nodes, {edge_index.shape[1]} Granger edges")

# ─── 5. Save ──────────────────────────────────────────────────────────────────
out_path = get_path("data/graphs/forecast_graphs.pt")
torch.save({
    'graphs':          context_graphs,
    'context_dates':   [str(d.date()) for d in context_dates],
    'forecast_target': FORECAST_TARGET_DATE,
    'tickers':         unique_tickers,
    'feature_cols':    feature_cols
}, out_path)

print(f"\n✅ Forecast context saved to '{out_path}'")
print(f"   Next step: python3 src/models/predict_future.py")
