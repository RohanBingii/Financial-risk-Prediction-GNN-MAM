# Regional Financial Risk Prediction using GNN-MAM

A research-grade pipeline designed to predict systemic financial risk among 25 regional banks in India. The model utilizes a **Graph Neural Network with Multiple Attention Mechanisms (GNN-MAM)** and integrates multi-modal data streams including bank fundamentals, macroeconomic indicators, and FinBERT-derived news sentiment.

## 🚀 Key Features

* **Multi-Modal Data Integration**: Combines fundamental balance sheet data, macroeconomic indicators (VIX, USD/INR, NIFTY 50), and FinBERT news sentiment analysis.
* **Empirical Risk Labels (MES)**: Uses Marginal Expected Shortfall (MES) instead of arbitrary heuristics to mathematically define systemic vulnerability based on stock market dynamics.
* **Dynamic Granger-Causal Networks**: Replaces static rule-based graphs with empirical graphs where edges represent statistically significant contagion pathways derived via Granger Causality on historical stock returns.
* **Spatio-Temporal Attention (GNN-MAM)**: 
  * *Spatial Attention (GAT)*: Learns risk propagation across the banking network.
  * *Temporal Attention (GRU + Attention)*: Learns how historical quarters influence future risk.

---

## 📂 Project Structure

The project has been refactored for clarity and reproducibility:

```text
GNN_MAM/
│
├── data/
│   ├── raw/                 # Original CSVs, RBI reports, News Headlines
│   ├── processed/           # Cleaned master datasets (e.g., Research_Master_Dataset.csv)
│   └── graphs/              # PyTorch Geometric (.pt) temporal graph objects
│
├── src/
│   ├── data_pipeline/       # Scripts to fetch market data, process NLP, fuse data
│   │   ├── process_news_sentiment.py
│   │   ├── fetch_comprehensive_market_data.py
│   │   └── fuse_research_data.py
│   │
│   ├── graph_pipeline/      # Scripts to construct dynamic networks
│   │   └── build_granger_network.py
│   │
│   └── models/              # GNN Architecture, Training, and Explainability
│       ├── model.py
│       ├── train.py
│       └── explainability.py
│
├── checkpoints/             # Saved PyTorch model weights (.pth)
└── README.md
```

---

## 🛠️ Step-by-Step Execution Guide

To reproduce the research results from scratch, execute the scripts in the following order. Make sure you are in the project root and your virtual environment is activated.

### 1. Data Processing & Fusion
Run the data pipelines to process news headlines using FinBERT, calculate the MES risk labels, and fuse all data into the master dataset.
```bash
python3 src/data_pipeline/process_news_sentiment.py
python3 src/data_pipeline/calculate_mes_labels.py
python3 src/data_pipeline/fuse_research_data.py
```
*Output: `data/processed/Research_Master_Dataset.csv`*

### 2. Network Construction
Generate the empirical contagion networks using Granger Causality to define edge weights between banks.
```bash
python3 src/graph_pipeline/build_granger_network.py
```
*Output: `data/graphs/empirical_temporal_graphs.pt`*

### 3. Model Training
Train the GNN-MAM model. The script is configured to heavily penalize False Negatives (using Weighted BCEWithLogitsLoss) to address the extreme class imbalance inherent in systemic risk forecasting.
```bash
python3 src/models/train.py
```
*Output: Model weights saved to `checkpoints/gnn_mam_model.pth`*

### 4. Explainability & Risk Reporting
Generate the final systemic risk predictions, analyze temporal relevance, and map spatial contagion pathways.
```bash
python3 src/models/explainability.py
```

---

## 🔮 Forecasting Future Quarters (e.g., Q2 2026)

To predict risk for a **future quarter where no ground truth labels exist yet**, follow these steps:

### Step A — Collect New Data (Your Side)
| What | Format | Where to save |
|---|---|---|
| Bank fundamentals for Q4 2025 & Q1 2026 | Same columns as `bank_financial_risk_data.csv` | Append rows to `data/processed/bank_financial_risk_data.csv` |
| News headlines for Oct 2025 – Mar 2026 | Same format as `economic_times_headlines_*.csv` | `data/raw/` |

> If you don't have new fundamentals yet, the pipeline will **forward-fill** the last known quarter automatically.

### Step B — Refresh Market & Macro Data
```bash
python3 src/data_pipeline/update_data_for_forecast.py
```
This re-downloads all stock prices and macro indicators (VIX, USD/INR, NIFTY50) up to today.

### Step C — Extend the Master Dataset
```bash
python3 src/data_pipeline/fuse_research_data.py          # if you added new fundamentals
# OR (if no new fundamentals yet)
python3 src/data_pipeline/prepare_forecast_features.py   # forward-fills automatically
```

### Step D — Build Forecast Graphs
Edit `FORECAST_TARGET_DATE` inside the script (default: `"2026-06-30"`), then run:
```bash
python3 src/graph_pipeline/build_forecast_graphs.py
```

### Step E — Generate the Forecast
```bash
python3 src/models/predict_future.py
```
Output includes a **tiered risk leaderboard** (🔴 High / 🟡 Moderate / 🟢 Low), temporal attention weights, and a full contagion map.

---

## 📊 Model Architecture Details


The GNN-MAM model (`src/models/model.py`) is explicitly designed to handle small, high-noise financial datasets:
* **Feature Encoder:** Maps 17 multi-modal features (Sentiment, Ratios, Macro) into a unified high-dimensional embedding.
* **Spatial Attention:** A Graph Attention Network (GAT) computes contagion influence based on the dynamic Granger-causal network.
* **Temporal Attention:** A 1-layer GRU captures temporal sequences (Look-back = 4 quarters), followed by a dense attention layer that calculates the predictive weight of each historical quarter.
* **Regularization:** Strong L2 Weight Decay (`1e-2`) and Dropout (`0.5`) are applied to prevent the network from overfitting the limited 15-quarter dataset.

## 📝 Research Output
The architecture successfully ranks mathematically vulnerable banks (`CENTRALBK.NS`, `PSB.NS`, etc.) at the top of the risk leaderboard, achieving a high degree of generalization (Test ROC-AUC ~ 0.67) on unseen quarters.
