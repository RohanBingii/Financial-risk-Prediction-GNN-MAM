import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score,accuracy_score
from model import GNN_MAM

import os
# Define project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "../../"))
def get_path(rel_path):
    return os.path.join(PROJECT_ROOT, rel_path)


print("🚀 Step 1: Loading Empirical Temporal Graphs...")
try:
    temporal_graphs = torch.load(get_path("data/graphs/empirical_temporal_graphs.pt"), weights_only=False)
except FileNotFoundError:
    print("❌ Error: 'empirical_temporal_graphs.pt' not found. Run build_granger_network.py first.")
    exit()

# Hyperparameters
SEQ_LEN = 4 # We look back 4 quarters (1 year) to predict the next quarter
NUM_FEATURES = temporal_graphs[0].num_node_features
HIDDEN_DIM = 32
EPOCHS = 100
LR = 0.005

print(f"Loaded {len(temporal_graphs)} sequential graphs.")

# 1. Prepare Sequential Data
# We create rolling windows of length SEQ_LEN.
# Input: Graphs [t, t+1, t+2, t+3]
# Target Label (Y): Labels from Graph [t+4]

sequences = []
targets = []

for i in range(len(temporal_graphs) - SEQ_LEN):
    seq = temporal_graphs[i : i + SEQ_LEN]
    # The label is the risk of the NEXT quarter
    target = temporal_graphs[i + SEQ_LEN].y
    
    sequences.append(seq)
    targets.append(target)

print(f"Created {len(sequences)} training sequences (Look-back = {SEQ_LEN} quarters).")

# 2. Train-Test Split (Chronological to prevent data leakage)
# E.g., train on first 8 sequences, test on remaining
split_idx = int(len(sequences) * 0.8)
train_seqs = sequences[:split_idx]
train_targets = targets[:split_idx]
test_seqs = sequences[split_idx:]
test_targets = targets[split_idx:]

print(f"Training sequences: {len(train_seqs)} | Testing sequences: {len(test_seqs)}")

# 3. Initialize Model, Loss, Optimizer
# Calculate class weights to handle imbalanced risk labels
num_pos = sum([torch.sum(t == 1).item() for t in train_targets])
num_neg = sum([torch.sum(t == 0).item() for t in train_targets])
pos_weight = torch.tensor([num_neg / num_pos]) if num_pos > 0 else torch.tensor([1.0])

print(f"Class Imbalance -> Positives: {num_pos}, Negatives: {num_neg}")
print(f"Applying Positive Weight: {pos_weight.item():.4f}")

model = GNN_MAM(num_features=NUM_FEATURES, hidden_dim=HIDDEN_DIM)
# Strong L2 Regularization (weight_decay) to combat small dataset overfitting
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-2)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

print("\n🚀 Step 2: Training the GNN-MAM Model...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    for seq, target in zip(train_seqs, train_targets):
        optimizer.zero_grad()
        
        # Output is now logits and reconstructions
        logits, x_recon_seq, _, _, _ = model(seq)
        
        # 1. Binary Classification Loss
        loss_bce = criterion(logits, target.float())
        
        # 2. Anomaly Detection / Reconstruction Loss (MSE)
        orig_x_seq = torch.stack([g.x for g in seq], dim=1)
        loss_mse = nn.MSELoss()(x_recon_seq, orig_x_seq)
        
        # Total combined loss
        loss = loss_bce + 0.5 * loss_mse
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
        # Convert logits to probabilities for metrics
        probs = torch.sigmoid(logits)
        all_preds.extend(probs.detach().numpy())
        all_targets.extend(target.numpy())
        
    # Print metrics every 10 epochs
    if (epoch + 1) % 10 == 0:
        preds_binary = [1 if p > 0.5 else 0 for p in all_preds]
        auc = roc_auc_score(all_targets, all_preds) if len(set(all_targets)) > 1 else 0
        f1 = f1_score(all_targets, preds_binary, zero_division=0)
        print(f"Epoch [{epoch+1:03d}/{EPOCHS}] - Loss: {total_loss/len(train_seqs):.4f} | Train AUC: {auc:.4f} | Train F1: {f1:.4f}")

print("\n🚀 Step 3: Evaluating on Test Set...")
model.eval()
test_preds = []
test_targets_list = []

with torch.no_grad():
    for seq, target in zip(test_seqs, test_targets):
        logits, _, _, _, _ = model(seq)
        risk_prob = torch.sigmoid(logits)
        test_preds.extend(risk_prob.numpy())
        test_targets_list.extend(target.numpy())

test_preds_binary = [1 if p > 0.5 else 0 for p in test_preds]
test_auc = roc_auc_score(test_targets_list, test_preds) if len(set(test_targets_list)) > 1 else 0
test_f1 = f1_score(test_targets_list, test_preds_binary, zero_division=0)
test_prec = precision_score(test_targets_list, test_preds_binary, zero_division=0)
test_rec = recall_score(test_targets_list, test_preds_binary, zero_division=0)
test_acc = accuracy_score(test_targets_list, test_preds_binary)

print(f"--- Test Results ---")
print(f"Accuracy : {test_acc:.4f}")
print(f"ROC-AUC  : {test_auc:.4f}")
print(f"F1-Score : {test_f1:.4f}")
print(f"Precision: {test_prec:.4f}")
print(f"Recall   : {test_rec:.4f}")

# Save the trained model with architecture metadata
torch.save({
    'state_dict': model.state_dict(),
    'num_features': NUM_FEATURES,
    'hidden_dim': HIDDEN_DIM
}, get_path("checkpoints/gnn_mam_model.pth"))
print("\n💾 Model saved to 'gnn_mam_model.pth'")
