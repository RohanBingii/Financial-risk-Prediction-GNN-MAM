"""
predict_future.py
────────────────────────────────────────────────────────────────
PURPOSE:
  Runs inference using the trained GNN-MAM model to predict
  systemic financial risk for a FUTURE quarter where no ground
  truth labels exist yet.

  No "Actual" column is shown — only model predictions.

USAGE:
  python3 src/models/predict_future.py

PREREQUISITES:
  1. python3 src/data_pipeline/update_data_for_forecast.py
  2. python3 src/data_pipeline/prepare_forecast_features.py
  3. python3 src/graph_pipeline/build_forecast_graphs.py
  4. Trained model: checkpoints/gnn_mam_model.pth
"""

import torch
import pandas as pd
import sys
import os
from model import GNN_MAM

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)

print("=" * 62)
print("   🔮 GNN-MAM  —  FUTURE SYSTEMIC RISK FORECAST")
print("=" * 62)

# ─── 1. Load Forecast Graphs ──────────────────────────────────────────────────
print("\n📂 Loading forecast context graphs...")
try:
    payload = torch.load(get_path("data/graphs/forecast_graphs.pt"), weights_only=False)
except FileNotFoundError:
    print("❌ Error: Run build_forecast_graphs.py first.")
    sys.exit()

context_graphs   = payload['graphs']
context_dates    = payload['context_dates']
forecast_target  = payload['forecast_target']
unique_tickers   = payload['tickers']

print(f"   Context window  : {context_dates[0]} → {context_dates[-1]}")
print(f"   Forecasting for : {forecast_target}")

# ─── 2. Load Model ────────────────────────────────────────────────────────────
print("\n📂 Loading trained GNN-MAM model...")
try:
    checkpoint   = torch.load(get_path("checkpoints/gnn_mam_model.pth"), weights_only=False)
    NUM_FEATURES = checkpoint['num_features']
    HIDDEN_DIM   = checkpoint['hidden_dim']
    model = GNN_MAM(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval()
except FileNotFoundError:
    print("❌ Error: Run train.py first.")
    sys.exit()

# ─── 3. Inference ─────────────────────────────────────────────────────────────
print("\n⚙️  Running inference...")
with torch.no_grad():
    logits, _, spatial_attn_list, temporal_attn_weights, _ = model(context_graphs)
    risk_prob = torch.sigmoid(logits)

# ─── 4. Risk Leaderboard ──────────────────────────────────────────────────────
print("\n" + "=" * 62)
print(f"  📊 SYSTEMIC RISK FORECAST — Q2 2026 ({forecast_target})")
print("=" * 62)
print(f"  {'Rank':<5} {'Bank Ticker':<22} {'Risk Score':>10}   {'Alert':>10}")
print("  " + "-" * 55)

results = []
for i, ticker in enumerate(unique_tickers):
    prob = risk_prob[i].item()
    results.append((ticker, prob))

results.sort(key=lambda x: x[1], reverse=True)

for rank, (ticker, prob) in enumerate(results, 1):
    if prob >= 0.65:
        alert = "🔴 HIGH RISK"
    elif prob >= 0.45:
        alert = "🟡 MODERATE"
    else:
        alert = "🟢 LOW RISK"
    print(f"  {rank:<5} {ticker:<22} {prob:>10.4f}   {alert}")

# ─── 5. Temporal Attention ────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  ⏳ TEMPORAL ATTENTION — Which History Quarter Mattered Most?")
print("=" * 62)
SEQ_LEN = len(context_dates)
avg_temporal = temporal_attn_weights.mean(dim=0).numpy()
for t in range(SEQ_LEN):
    bar = "█" * int(avg_temporal[t] * 40)
    print(f"  {context_dates[t]}  {bar:<40} {avg_temporal[t]:.4f}")

# ─── 6. Top Contagion Edges ───────────────────────────────────────────────────
print("\n" + "=" * 62)
print("  🕸️  CONTAGION MAP — Most Influential Risk Channels")
print("=" * 62)

recent_edge_index, recent_alpha = spatial_attn_list[-1]
if recent_edge_index.shape[1] == 0:
    print("  No contagion edges detected in the most recent context quarter.")
else:
    alpha_mean = recent_alpha.mean(dim=-1)
    influence  = {}
    for e in range(recent_edge_index.shape[1]):
        src = recent_edge_index[0, e].item()
        dst = recent_edge_index[1, e].item()
        w   = alpha_mean[e].item()
        key = (unique_tickers[src], unique_tickers[dst])
        influence[key] = influence.get(key, 0) + w

    sorted_edges = sorted(influence.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  {'Source Bank':<22} → {'Target Bank':<22}  {'Attention':>10}")
    print("  " + "-" * 58)
    for (src, dst), w in sorted_edges[:12]:
        if src != dst:   # Hide self-loops for cleaner output
            print(f"  {src:<22} → {dst:<22}  {w:>10.4f}")

# ─── 7. Per-Bank Detail for Top 5 ────────────────────────────────────────────
print("\n" + "=" * 62)
print("  🏦 TOP 5 AT-RISK BANKS — Contagion Breakdown")
print("=" * 62)
most_risky = [i for i, (_, p) in enumerate(results) if True][:5]
top5_tickers = [results[r][0] for r in range(5)]

for bank_name in top5_tickers:
    bank_idx = unique_tickers.index(bank_name)
    prob     = risk_prob[bank_idx].item()
    alert    = "🔴" if prob >= 0.65 else ("🟡" if prob >= 0.45 else "🟢")
    print(f"\n  {alert} [{bank_name}]  Risk Score: {prob:.4f}")

    target_mask = recent_edge_index[1] == bank_idx
    src_nodes   = recent_edge_index[0][target_mask]
    src_weights = alpha_mean[target_mask]

    if len(src_nodes) == 0:
        print("     No incoming Granger-causal edges detected.")
    else:
        sorted_src = torch.argsort(src_weights, descending=True)
        for idx in sorted_src[:4]:
            src_ticker = unique_tickers[src_nodes[idx].item()]
            w = src_weights[idx].item()
            if w > 0.01:
                print(f"     ← Influenced by {src_ticker:<22} (weight: {w:.4f})")

print("\n" + "=" * 62)
print("  🎉 Forecast Complete!")
print("=" * 62)
print(f"\n  ⚠️  DISCLAIMER: These are model predictions based on")
print(f"  historical patterns and multi-modal features.")
print(f"  Always validate with domain expertise before action.\n")
