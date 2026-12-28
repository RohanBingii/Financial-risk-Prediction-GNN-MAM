import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool

class FeatureSelfAttention(nn.Module):
    """
    Feature Self-Attention:
    Dynamically models the correlation between different feature variables 
    (e.g., Sentiment vs. Ratios) for each bank using a Query-Key-Value mechanism.
    """
    def __init__(self, num_features, feature_dim=8, num_heads=2):
        super(FeatureSelfAttention, self).__init__()
        # Embed each scalar feature into a feature_dim vector
        self.feature_embeddings = nn.Parameter(torch.randn(1, num_features, feature_dim))
        self.attention = nn.MultiheadAttention(embed_dim=feature_dim, num_heads=num_heads, batch_first=True)
        self.flatten_dim = num_features * feature_dim
        
    def forward(self, x):
        # x: (N, num_features)
        # Multiply each scalar by its corresponding embedding vector
        x_emb = x.unsqueeze(-1) * self.feature_embeddings # (N, num_features, feature_dim)
        
        # Self-attention across features
        attn_out, attn_weights = self.attention(x_emb, x_emb, x_emb) # (N, num_features, feature_dim)
        
        # Flatten back
        out = attn_out.reshape(x.shape[0], -1) # (N, num_features * feature_dim)
        return out, attn_weights


class SpatialAttention(nn.Module):
    """
    Spatial Attention (Node-Level):
    Uses Graph Attention Network (GAT) to learn the structural dependencies 
    between different banks in the same quarter based on Granger Causality Edges.
    """
    def __init__(self, in_channels, hidden_channels, heads=4):
        super(SpatialAttention, self).__init__()
        assert hidden_channels % heads == 0, "hidden_channels must be divisible by heads"
        # Multi-head GAT for multiple structural perspectives
        self.gat1 = GATConv(in_channels, hidden_channels // heads, heads=heads, concat=True, dropout=0.5)
        self.norm = nn.LayerNorm(hidden_channels)

    def forward(self, x, edge_index, edge_attr):
        out, alpha = self.gat1(x, edge_index, edge_attr=edge_attr, return_attention_weights=True)
        out = F.elu(out)
        return self.norm(out), alpha

class TemporalAttention(nn.Module):
    """
    Temporal Attention:
    Applies attention across time steps (quarters) to weight historical 
    graph embeddings differently based on their relevance to future risk.
    """
    def __init__(self, hidden_channels):
        super(TemporalAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.Tanh(),
            nn.Linear(hidden_channels // 2, 1)
        )

    def forward(self, h_seq):
        scores = self.attention(h_seq)
        weights = F.softmax(scores, dim=1)
        context_vector = torch.sum(weights * h_seq, dim=1)
        return context_vector, weights.squeeze(-1)

class GNN_MAM(nn.Module):
    """
    Graph Neural Network with Multiple Attention Mechanisms (GNN-MAM)
    Simplified to prevent overfitting on small financial datasets.
    """
    def __init__(self, num_features, hidden_dim=32, num_heads=4):
        super(GNN_MAM, self).__init__()
        
        self.feature_attn = FeatureSelfAttention(num_features, feature_dim=8, num_heads=2)
        
        self.feature_encoder = nn.Sequential(
            nn.Linear(self.feature_attn.flatten_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(),
            nn.Dropout(0.3)
        )
        
        self.spatial_attn = SpatialAttention(hidden_dim, hidden_dim, heads=num_heads)
        
        # Reconstruction decoder for Anomaly Detection Loss
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, num_features)
        )
        
        # 1-Layer GRU is sufficient for 4-step sequences
        self.rnn = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        
        self.temporal_attn = TemporalAttention(hidden_dim)
        
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, sequence_graphs):
        """
        sequence_graphs: list of PyG Data objects representing consecutive quarters.
        """
        spatial_embeddings = []
        spatial_attention_weights = []
        feature_attention_weights = []
        reconstructions = []
        
        # Process each graph in the temporal window
        for graph in sequence_graphs:
            x, edge_index, edge_attr = graph.x, graph.edge_index, graph.edge_attr
            
            # 1. Feature Self-Attention (Novelty)
            x_feat, f_attn = self.feature_attn(x)
            feature_attention_weights.append(f_attn)
            
            # Encode multi-modal features
            x_emb = self.feature_encoder(x_feat)
            
            # Extract spatial dependencies (contagion)
            node_emb, alpha = self.spatial_attn(x_emb, edge_index, edge_attr)
            
            # 2. Reconstruct features for Anomaly Detection (Novelty)
            x_recon = self.decoder(node_emb)
            
            spatial_embeddings.append(node_emb)
            spatial_attention_weights.append(alpha)
            reconstructions.append(x_recon)
            
        # Stack into Sequence: [Num_Banks, Seq_Len, Hidden_Dim]
        h_seq = torch.stack(spatial_embeddings, dim=1)
        x_recon_seq = torch.stack(reconstructions, dim=1)
        
        # Pass through RNN to capture temporal dynamics
        rnn_out, _ = self.rnn(h_seq)
        
        # Apply Temporal Attention
        final_state, temporal_attention_weights = self.temporal_attn(rnn_out)
        
        # Predict Risk Score (Probability)
        risk_prob = self.classifier(final_state).squeeze(-1)
        
        return risk_prob, x_recon_seq, spatial_attention_weights, temporal_attention_weights, feature_attention_weights
