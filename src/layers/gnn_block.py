import torch
import torch.nn as nn
from src.layers.knn_graph import get_knn_graph
from src.layers.gcn_block import GCNBlock

class GNNBlock(nn.Module):
    """
    A block containing a shared KNN graph calculator and multiple GCN layers.
    Corresponds to 'GNN Block' in the MLGCN paper.
    """
    def __init__(self, in_channels, hidden_channels, k=20, num_layers=1):
        super(GNNBlock, self).__init__()
        self.k = k
        self.num_layers = num_layers
        
        self.layers = nn.ModuleList()
        
        # First layer transforms input to hidden
        self.layers.append(GCNBlock(in_channels, hidden_channels))
        
        # Subsequent layers (if any) keep dimension
        for _ in range(num_layers - 1):
            self.layers.append(GCNBlock(hidden_channels, hidden_channels))

    def forward(self, x):
        # x: (B, C, N)
        
        # 1. Precompute KNN Graph ONCE for this block [Optimization]
        # We calculate distance on the feature space 'x'
        knn_idx = get_knn_graph(x, k=self.k) # (B, N, k)
        
        current_x = x
        
        # 2. Pass through multiple GCN layers reusing the same graph
        for layer in self.layers:
            # Paper mentions concatenating input to output for some variants, 
            # but for standard MLGCN/DGCNN blocks, we usually just pass forward 
            # or use residual connections. We'll stick to sequential for Light version.
            current_x = layer(current_x, knn_idx)
            
        return current_x
