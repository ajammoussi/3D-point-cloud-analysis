import torch
import torch.nn as nn

class GCNBlock(nn.Module):
    """
    A single Graph Convolutional Layer that uses a PRECOMPUTED KNN graph.
    """
    def __init__(self, in_channels, out_channels):
        super(GCNBlock, self).__init__()
        
        # Input to MLP is cat(x_i, x_j - x_i), so 2 * in_channels
        self.mlp = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x, knn_idx):
        """
        Args:
            x: (B, C, N) Input features
            knn_idx: (B, N, k) Precomputed neighbor indices
        """
        B, C, N = x.shape
        k = knn_idx.shape[2]

        # 1. Gathering neighbors
        # We need to fetch features for every index in knn_idx
        # Flatten x to (B*N, C)
        x_flat = x.transpose(1, 2).contiguous().view(B*N, C)
        
        # Calculate flattened indices
        # We offset the indices by batch_index * num_points
        batch_offset = torch.arange(B, device=x.device).view(B, 1).mul(N).repeat(1, N*k).view(-1)
        idx_flat = knn_idx.contiguous().view(B*N*k) + batch_offset
        
        # Gather: (B*N*k, C) -> (B, N, k, C)
        x_j = torch.index_select(x_flat, 0, idx_flat).view(B, N, k, C)
        
        # Permute to (B, C, N, k) for Conv2d
        x_j = x_j.permute(0, 3, 1, 2)

        # 2. Prepare x_i (center points)
        # (B, C, N) -> (B, C, N, 1) -> (B, C, N, k)
        x_i = x.unsqueeze(-1).repeat(1, 1, 1, k)

        # 3. Edge Feature Calculation: cat(x_i, x_j - x_i)
        edge_feature = torch.cat([x_i, x_j - x_i], dim=1) # (B, 2*C, N, k)

        # 4. Message Passing (MLP)
        out = self.mlp(edge_feature) # (B, Out_C, N, k)

        # 5. Aggregation (Max Pooling)
        out = out.max(dim=-1, keepdim=False)[0] # (B, Out_C, N)
        
        return out
