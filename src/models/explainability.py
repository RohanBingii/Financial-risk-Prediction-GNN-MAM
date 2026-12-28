import torch
import numpy as np
import pandas as pd
import sys
from model import GNN_MAM

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)


print("🔍 GNN-MAM Multi-Modal Explainability Report")
print("=" * 60)

# ─── 1. Load Data & Model ───────────────────────────────────────
print("\n🚀 Step 1: Loading Empirical Graphs and Trained Model...")

try:
    temporal_graphs = torch.load(get_path("data/graphs/empirical_temporal_graphs.pt"), weights_only=False)
except FileNotFoundError:
    print("❌ Error: Run build_granger_network.py first."); sys.exit()

try:
    master_df = pd.read_csv(get_path("data/processed/Research_Master_Dataset.csv"))
    master_df['Date'] = pd.to_datetime(master_df['Date'])
except FileNotFoundError:
    print("❌ Error: Run fuse_research_data.py first."); sys.exit()

try:
    checkpoint = torch.load(get_path("checkpoints/gnn_mam_model.pth"), weights_only=False)
    NUM_FEATURES = checkpoint['num_features']
    HIDDEN_DIM   = checkpoint['hidden_dim']
    model = GNN_MAM(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
    model.load_state_dict(checkpoint['state_dict'])
except FileNotFoundError:
    print("❌ Error: Run train.py first."); sys.exit()

SEQ_LEN = 4

model.eval()

# Sorted tickers — identical to what build_granger_network.py used
unique_tickers = sorted(master_df['Ticker'].unique())
num_banks      = len(unique_tickers)
unique_dates   = sorted(master_df['Date'].unique())

# ─── 2. Choose the MOST RECENT evaluation window ────────────────
sequence = temporal_graphs[-SEQ_LEN - 1 : -1]  # 4 quarters as context
target   = temporal_graphs[-1].y                # last quarter labels
last_q   = unique_dates[-1]

print(f"   Explaining predictions for quarter ending: {pd.Timestamp(last_q).strftime('%Y-%m-%d')}")

# ─── 3. Forward pass ────────────────────────────────────────────
print("\n🚀 Step 2: Running Inference and Extracting All Attention Weights...")
with torch.no_grad():
    logits, _, spatial_attn_list, temporal_attn_weights, _ = model(sequence)
    risk_prob = torch.sigmoid(logits)

# ─── 4. Systemic Risk Leaderboard ───────────────────────────────
print("\n" + "=" * 60)
print("📊 SYSTEMIC RISK PREDICTIONS (Final Quarter)")
print("=" * 60)
print(f"{'Rank':<5} {'Bank Ticker':<20} {'Risk Prob':>10} {'Actual':>8} {'Verdict':>10}")
print("-" * 60)

probs_list = []
for i, ticker in enumerate(unique_tickers):
    prob = risk_prob[i].item()
    actual = int(target[i].item())
    probs_list.append((ticker, prob, actual))

# Sort by predicted risk, descending
probs_list.sort(key=lambda x: x[1], reverse=True)
for rank, (ticker, prob, actual) in enumerate(probs_list, 1):
    verdict = "⚠️ RISKY" if prob > 0.5 else "✅ SAFE"
    actual_str = "YES" if actual == 1 else "NO"
    print(f"{rank:<5} {ticker:<20} {prob:>10.4f} {actual_str:>8} {verdict:>10}")

# ─── 5. Temporal Attention: Which Quarter Mattered Most? ────────
print("\n" + "=" * 60)
print("⏳ TEMPORAL ATTENTION — Which History Window Mattered Most?")
print("=" * 60)
# temporal_attn_weights: [Num_Banks, Seq_Len]  (from TemporalAttention)
avg_temporal = temporal_attn_weights.mean(dim=0).numpy()
for t in range(SEQ_LEN):
    q_date = pd.Timestamp(unique_dates[-(SEQ_LEN + 1) + t]).strftime('%Y Q%q')
    bar_len = int(avg_temporal[t] * 40)
    bar = "█" * bar_len
    print(f"  T-{SEQ_LEN - t}  [{q_date}]  {bar:<40} {avg_temporal[t]:.4f}")

# ─── 6. Spatial / Contagion Attention: Risk Propagation Map ─────
print("\n" + "=" * 60)
print("🕸️  SPATIAL ATTENTION — Contagion Analysis (Most Recent Quarter)")
print("=" * 60)

# The last graph in the sequence (most recent)
recent_edge_index, recent_alpha = spatial_attn_list[-1]
# recent_alpha: [num_edges, heads]  → average across heads
if recent_edge_index.shape[1] == 0:
    print("  No edges in the final quarter. The network was fully disconnected.")
else:
    recent_alpha_mean = recent_alpha.mean(dim=-1)  # [num_edges]

    # Build an influence matrix [i→j] with summed attention weights
    influence = {}
    for e_idx in range(recent_edge_index.shape[1]):
        src = recent_edge_index[0, e_idx].item()
        dst = recent_edge_index[1, e_idx].item()
        w   = recent_alpha_mean[e_idx].item()
        key = (unique_tickers[src], unique_tickers[dst])
        influence[key] = influence.get(key, 0) + w

    # Sort all edges by weight
    sorted_edges = sorted(influence.items(), key=lambda x: x[1], reverse=True)

    print(f"\n  {'Source Bank':<22} {'→'} {'Target Bank':<22} {'Attention':>10}")
    print("  " + "-" * 58)
    for (src, dst), weight in sorted_edges[:15]:  # Top-15 edges
        print(f"  {src:<22} → {dst:<22} {weight:>10.4f}")

# ─── 7. Per-Bank Vulnerability Score ────────────────────────────
print("\n" + "=" * 60)
print("🏦 PER-BANK VULNERABILITY BREAKDOWN (Most Risky Banks)")
print("=" * 60)
# For each risky bank, show which banks were their top influencers
most_risky_idx = torch.argsort(risk_prob, descending=True).numpy()

if recent_edge_index.shape[1] > 0:
    for bank_idx in most_risky_idx[:5]:  # Top 5 riskiest banks
        bank_name = unique_tickers[bank_idx]
        prob = risk_prob[bank_idx].item()
        print(f"\n  📌 [{bank_name}] — Predicted Risk: {prob:.4f}")

        # Find all incoming edges to this bank
        target_mask = recent_edge_index[1] == bank_idx
        src_nodes   = recent_edge_index[0][target_mask]
        src_weights = recent_alpha_mean[target_mask]

        if len(src_nodes) == 0:
            print(f"     No incoming Granger-causal edges found.")
        else:
            sorted_src = torch.argsort(src_weights, descending=True)
            for idx in sorted_src:
                src_ticker = unique_tickers[src_nodes[idx].item()]
                w = src_weights[idx].item()
                print(f"     ← Influenced by {src_ticker:<20} (Attention: {w:.4f})")

print("\n" + "=" * 60)
print("🎉 Explainability Report Complete!")
print("=" * 60)
